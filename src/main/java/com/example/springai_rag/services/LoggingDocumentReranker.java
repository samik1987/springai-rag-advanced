package com.example.springai_rag.services;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.postretrieval.document.DocumentPostProcessor;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

public class LoggingDocumentReranker implements DocumentPostProcessor {

    private static final Logger log = LoggerFactory.getLogger(LoggingDocumentReranker.class);
    private static final int KEEP = 3;

    private final ChatClient chatClient;
    private List<Document> forwarded = List.of();

    public LoggingDocumentReranker(ChatClient chatClient) {
        this.chatClient = chatClient;
    }

    public List<Document> forwarded() {
        return forwarded;
    }

    @Override
    public List<Document> process(Query query, List<Document> documents) {
        List<Document> candidates = dedupe(documents);
        if (candidates.isEmpty()) {
            forwarded = candidates;
            log.info("chatv3 forwarded count=0 from retrieved=0");
            return candidates;
        }
        if (candidates.size() == 1) {
            forwarded = candidates;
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
        log.info("chatv3 forwarded count={} from retrieved={}", reranked.size(), candidates.size());
        return reranked;
    }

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

    private String prompt(String question, List<Document> documents) {
        StringBuilder prompt = new StringBuilder();
        prompt.append("Question:\n").append(question).append("\n\nChunks:\n");
        for (Document document : documents) {
            prompt.append("id=").append(document.getId()).append('\n');
            prompt.append(preview(document.getText(), 500)).append("\n\n");
        }
        return prompt.toString();
    }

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

    private double scoreOf(Document document) {
        return document.getScore() == null ? 0 : document.getScore();
    }

    private String metadata(Document document, String key) {
        Object value = document.getMetadata().get(key);
        return value == null ? "" : String.valueOf(value);
    }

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
