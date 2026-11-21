package com.example.springai_rag.services;

import org.springframework.ai.chat.evaluation.FactCheckingEvaluator;
import org.springframework.ai.chat.evaluation.RelevancyEvaluator;
import org.springframework.ai.document.Document;
import org.springframework.ai.evaluation.EvaluationRequest;
import org.springframework.ai.evaluation.EvaluationResponse;
import org.springframework.stereotype.Service;

import java.util.List;

@Service
public class RagEvaluationService {

    private final RelevancyEvaluator relevancyEvaluator;
    private final FactCheckingEvaluator factCheckingEvaluator;

    public RagEvaluationService(
            RelevancyEvaluator relevancyEvaluator,
            FactCheckingEvaluator factCheckingEvaluator) {

        this.relevancyEvaluator = relevancyEvaluator;
        this.factCheckingEvaluator = factCheckingEvaluator;
    }

    public void evaluate(
            String question,
            List<Document> retrievedDocuments,
            String generatedAnswer) {

        EvaluationRequest request =
            new EvaluationRequest(
                question,
                retrievedDocuments,
                generatedAnswer
            );

        // 1. Evaluate answer relevance
        EvaluationResponse relevance =
            relevancyEvaluator.evaluate(request);

        // 2. Evaluate factual grounding
        EvaluationResponse factuality =
            factCheckingEvaluator.evaluate(request);

        System.out.println(
            "Relevance Passed: " + relevance.isPass()
        );

        System.out.println(
            "Fact Checking Passed: " + factuality.isPass()
        );

        if (!factuality.isPass()) {
            System.out.println(
                "Potential hallucination detected!"
            );
        }
    }
}
