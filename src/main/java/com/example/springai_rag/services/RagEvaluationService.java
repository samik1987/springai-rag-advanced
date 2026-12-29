package com.example.springai_rag.services;

import com.example.springai_rag.eval.EvalMetrics;
import com.example.springai_rag.eval.RagasClient;
import com.example.springai_rag.eval.RagasResult;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.evaluation.FactCheckingEvaluator;
import org.springframework.ai.chat.evaluation.RelevancyEvaluator;
import org.springframework.ai.document.Document;
import org.springframework.ai.evaluation.EvaluationRequest;
import org.springframework.ai.evaluation.EvaluationResponse;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Runs post-answer quality checks and records their metrics. Spring AI judges relevance and
 * context support; the optional RAGAS sidecar supplies additional scores. These are model-based
 * estimates for training/monitoring, not proof that an answer is correct and not an answer filter.
 */
@Service
public class RagEvaluationService {

    private static final Logger log = LoggerFactory.getLogger(RagEvaluationService.class);

    private final RelevancyEvaluator relevancyEvaluator;
    private final FactCheckingEvaluator factCheckingEvaluator;
    private final RagasClient ragasClient;
    private final EvalMetrics evalMetrics;

    /** Keeps judge clients, sidecar transport, and metric recording as separate injected dependencies. */
    public RagEvaluationService(
            RelevancyEvaluator relevancyEvaluator,
            FactCheckingEvaluator factCheckingEvaluator,
            RagasClient ragasClient,
            EvalMetrics evalMetrics) {
        this.relevancyEvaluator = relevancyEvaluator;
        this.factCheckingEvaluator = factCheckingEvaluator;
        this.ragasClient = ragasClient;
        this.evalMetrics = evalMetrics;
    }

    /**
     * Scores a generated answer against its question and retrieved documents, then publishes results.
     * Individual model-judge failures do not invent a zero score. Duration is recorded in finally.
     *
     * @param endpoint route label used to tag monitoring metrics
     * @param question original user question
     * @param retrievedDocuments reference chunks supplied to answer evaluation
     * @param generatedAnswer completed answer text
     * @param recallAt5 caller-supplied training estimate, not independently labeled ground truth
     */
    public void evaluate(
            String endpoint,
            String question,
            List<Document> retrievedDocuments,
            String generatedAnswer,
            double recallAt5) {

        long started = System.nanoTime();
        try {
            EvaluationRequest request =
                new EvaluationRequest(
                    question,
                    retrievedDocuments,
                    generatedAnswer
                );

            Map<String, Double> scores = new LinkedHashMap<>();

            try {
                EvaluationResponse relevance = relevancyEvaluator.evaluate(request);
                log.info("Relevance passed={}", relevance.isPass());
                scores.put("spring_relevance", relevance.isPass() ? 1.0 : 0.0);
            }
            catch (RuntimeException exception) {
                log.warn("Relevance evaluation failed: {}", exception.getMessage());
            }

            try {
                EvaluationResponse factuality = factCheckingEvaluator.evaluate(request);
                log.info("Fact checking passed={}", factuality.isPass());
                scores.put("spring_fact_checking", factuality.isPass() ? 1.0 : 0.0);
                scores.put("hallucination", factuality.isPass() ? 0.0 : 1.0);
                if (!factuality.isPass()) {
                    log.info("Evaluator flagged a potentially unsupported answer");
                }
            }
            catch (RuntimeException exception) {
                log.warn("Fact checking evaluation failed: {}", exception.getMessage());
            }

            RagasResult ragas = ragasClient.evaluate(question, contexts(retrievedDocuments), generatedAnswer);
            scores.putAll(ragas.scores());
            scores.put("recall_at_5", recallAt5);
            if (scores.containsKey("spring_relevance") && scores.containsKey("spring_fact_checking")) {
                scores.put("eval_pass", passed(scores) ? 1.0 : 0.0);
            }

            for (Map.Entry<String, Double> score : scores.entrySet()) {
                evalMetrics.record(endpoint, score.getKey(), score.getValue());
                log.info("eval endpoint={} metric={} score={}", endpoint, score.getKey(), score.getValue());
            }
            evalMetrics.recordTokens(ragas.totalTokens());
        }
        finally {
            evalMetrics.recordLatency(endpoint, System.nanoTime() - started);
        }
    }

    /** Requires both Spring judges to pass and applies thresholds to additional scores when present. */
    private boolean passed(Map<String, Double> scores) {
        boolean pass = scores.get("spring_relevance") == 1.0 && scores.get("spring_fact_checking") == 1.0;
        if (scores.containsKey("faithfulness")) {
            pass = pass && scores.get("faithfulness") >= 0.7;
        }
        if (scores.containsKey("answer_correctness")) {
            pass = pass && scores.get("answer_correctness") >= 0.7;
        }
        if (scores.containsKey("context_precision")) {
            pass = pass && scores.get("context_precision") >= 0.5;
        }
        return pass;
    }

    /** Sends at most eight nonblank previews of 4,000 characters each to bound the sidecar request. */
    private List<String> contexts(List<Document> documents) {
        List<String> contexts = new ArrayList<>();
        if (documents == null) {
            return contexts;
        }
        for (Document document : documents) {
            String text = document.getText();
            if (text == null || text.isBlank()) {
                continue;
            }
            contexts.add(text.length() <= 4000 ? text : text.substring(0, 4000));
            if (contexts.size() == 8) {
                break;
            }
        }
        return contexts;
    }
}
