package com.example.springai_rag.services;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.postretrieval.document.DocumentPostProcessor;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Reorders retrieved candidates for a question using scores requested from a chat model.
 * Vector retrieval chooses the candidates first; this class does not search the whole database.
 * It keeps at most three and falls back to vector order if scoring fails. Instances are request-local
 * because they store forwarded results and an evaluation estimate.
 */
public class LoggingDocumentReranker implements DocumentPostProcessor {

    private static final Logger log = LoggerFactory.getLogger(LoggingDocumentReranker.class);
    private static final int KEEP = 3;

    private static final double RELEVANT_SCORE = 0.5;

    private final ChatClient chatClient;
    private List<Document> forwarded = List.of();
    private double recallAt5;

    /** Receives the scoring client; model scores are requested during process, not construction. */
    public LoggingDocumentReranker(ChatClient chatClient) {
        this.chatClient = chatClient;
    }

    /** Returns the most recent kept candidates so evaluation can inspect the actual answer context. */
    public List<Document> forwarded() {
        return forwarded;
    }

    /** Returns the latest model-judged top-five estimate, not ground-truth retrieval recall. */
    public double recallAt5() {
        return recallAt5;
    }

    /**
     * Removes duplicate IDs, requests relevance scores, sorts descending, and returns the top three.
     * Empty or single-candidate inputs need no scoring call. Tied/missing scores keep vector order.
     */
    @Override
    public List<Document> process(Query query, List<Document> documents) {
        List<Document> candidates = dedupe(documents);
        if (candidates.isEmpty()) {
            forwarded = candidates;
            recallAt5 = 0;
            log.info("chatv3 forwarded count=0 from retrieved=0");
            return candidates;
        }
        if (candidates.size() == 1) {
            forwarded = candidates;
            recallAt5 = 1;
            logRanked(1, 1, candidates.get(0), null, true);
            log.info("chatv3 forwarded count=1 from retrieved=1");
            return candidates;
        }

        Map<String, Double> rerankScores = score(query.text(), candidates);
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < candidates.size(); i++) {
            order.add(i);
        }
        order.sort(Comparator
                .comparing((Integer index) -> rerankScores.getOrDefault(candidates.get(index).getId(), 0.0))
                .reversed()
                .thenComparingInt(index -> index));

        List<Document> reranked = new ArrayList<>();
        for (int rank = 0; rank < order.size(); rank++) {
            int vectorRank = order.get(rank) + 1;
            Document document = candidates.get(order.get(rank));
            boolean kept = rank < KEEP;
            logRanked(rank + 1, vectorRank, document, rerankScores.get(document.getId()), kept);
            if (kept) {
                reranked.add(document);
            }
        }
        forwarded = reranked;
        recallAt5 = recallAt5(candidates, rerankScores, reranked);
        log.info("chatv3 recallAt5={} forwarded count={} from retrieved={}", recallAt5, reranked.size(), candidates.size());
        return reranked;
    }

    /**
     * Estimates how many model-judged relevant candidates appeared in the first five retrieved IDs.
     * Relevance means score at least 0.5; without such scores, kept candidates are the fallback.
     * This is a teaching diagnostic rather than a benchmark against independently labeled answers.
     */
    private double recallAt5(List<Document> byVectorRank, Map<String, Double> rerankScores, List<Document> kept) {
        List<Document> relevant = new ArrayList<>();
        for (Document document : byVectorRank) {
            Double score = rerankScores.get(document.getId());
            if (score != null && score >= RELEVANT_SCORE) {
                relevant.add(document);
            }
        }
        if (relevant.isEmpty()) {
            relevant = kept;
        }
        if (relevant.isEmpty()) {
            return 0;
        }
        Set<String> top5 = new HashSet<>();
        int limit = Math.min(5, byVectorRank.size());
        for (int i = 0; i < limit; i++) {
            top5.add(byVectorRank.get(i).getId());
        }
        int hits = 0;
        for (Document document : relevant) {
            if (top5.contains(document.getId())) {
                hits++;
            }
        }
        return hits / (double) relevant.size();
    }

    /** Makes the chat-model scoring call; on a runtime failure, returns an empty map for fallback ordering. */
    private Map<String, Double> score(String question, List<Document> documents) {
        try {
            String response = chatClient.prompt()
                    .system("""
                            Rank these chunks by how well each one answers the question.
                            Reply with one line per chunk and no other text:
                            <id> <score>
                            The score is a decimal from 0 to 1. Higher means more relevant.
                            """)
                    .user(prompt(question, documents))
                    .call()
                    .content();
            return parseScores(response);
        }
        catch (RuntimeException exception) {
            log.warn("chatv3 rerank failed, keeping vector-search order: {}", exception.getMessage());
            return Map.of();
        }
    }

    /**
     * Formats the question and ID-labeled previews. Only the first 500 normalized characters of
     * each chunk reach the scoring model, so relevance information beyond that preview is unseen.
     */
    private String prompt(String question, List<Document> documents) {
        StringBuilder prompt = new StringBuilder();
        prompt.append("Question:\n").append(question).append("\n\nChunks:\n");
        for (Document document : documents) {
            prompt.append("id=").append(document.getId()).append('\n');
            prompt.append(preview(document.getText(), 500)).append("\n\n");
        }
        return prompt.toString();
    }

    /** Reads numeric score lines, tolerating code fences and id= prefixes; malformed lines are skipped. */
    private Map<String, Double> parseScores(String response) {
        Map<String, Double> scores = new LinkedHashMap<>();
        if (response == null) {
            return scores;
        }
        for (String line : response.split("\\R")) {
            String cleaned = line.trim();
            if (cleaned.isEmpty() || cleaned.startsWith("```")) {
                continue;
            }
            int splitAt = cleaned.lastIndexOf(' ');
            if (splitAt <= 0) {
                continue;
            }
            String id = cleaned.substring(0, splitAt).trim();
            if (id.startsWith("id=")) {
                id = id.substring(3);
            }
            try {
                scores.put(id, Double.parseDouble(cleaned.substring(splitAt + 1).trim()));
            }
            catch (NumberFormatException ignored) {
                // Skip a line the model did not format as "<id> <score>".
            }
        }
        return scores;
    }

    /** Keeps one candidate per ID, preferring the higher vector score while retaining insertion order. */
    private List<Document> dedupe(List<Document> documents) {
        Map<String, Document> unique = new LinkedHashMap<>();
        for (Document document : documents) {
            Document existing = unique.get(document.getId());
            if (existing == null || scoreOf(document) > scoreOf(existing)) {
                unique.put(document.getId(), document);
            }
        }
        return new ArrayList<>(unique.values());
    }

    /** Logs original versus reranked order, source details, and whether the answer receives the chunk. */
    private void logRanked(int rank, int vectorRank, Document document, Double rerankScore, boolean kept) {
        log.info(
                "chatv3 reranked rank={} vectorRank={} rerankScore={} vectorScore={} id={} file={} page={} chunkIndex={} preview={}",
                rank,
                vectorRank,
                rerankScore == null ? "" : rerankScore,
                document.getScore() == null ? "" : document.getScore(),
                document.getId(),
                metadata(document, "file_name"),
                metadata(document, "page_number"),
                metadata(document, "index"),
                preview(document.getText(), 160)
        );
        if (kept) {
            log.info(
                    "chatv3 forwarded rank={} id={} file={} page={} chunkIndex={} preview={}",
                    rank,
                    document.getId(),
                    metadata(document, "file_name"),
                    metadata(document, "page_number"),
                    metadata(document, "index"),
                    preview(document.getText(), 160)
            );
        }
    }

    /** Treats a missing vector score as zero when choosing between duplicate candidate IDs. */
    private double scoreOf(Document document) {
        return document.getScore() == null ? 0 : document.getScore();
    }

    /** Reads optional source metadata as display text without producing null in logs. */
    private String metadata(Document document, String key) {
        Object value = document.getMetadata().get(key);
        return value == null ? "" : String.valueOf(value);
    }

    /** Collapses whitespace and truncates text for compact scoring prompts or diagnostic logging. */
    private String preview(String text, int maxLength) {
        if (text == null || text.isBlank()) {
            return "";
        }
        String oneLine = text.replaceAll("\\s+", " ").trim();
        if (oneLine.length() <= maxLength) {
            return oneLine;
        }
        return oneLine.substring(0, maxLength) + "...";
    }
}
