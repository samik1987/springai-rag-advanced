package com.example.springai_rag.services;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.preretrieval.query.transformation.QueryTransformer;

/**
 * Decorates Spring AI's query transformer with a call count and before/after logging.
 * The delegate rewrites the question; this wrapper shows what changed during a chatv3 request.
 */
public class LoggingRewriteQueryTransformer implements QueryTransformer {

    private static final Logger log = LoggerFactory.getLogger(LoggingRewriteQueryTransformer.class);

    private final QueryTransformer delegate;
    private int calls;

    /** Receives the real rewriting transformer rather than duplicating its prompt/model logic. */
    public LoggingRewriteQueryTransformer(QueryTransformer delegate) {
        this.delegate = delegate;
    }

    /** Counts and delegates a rewrite, logs shortened input/output text, and returns the rewritten query. */
    @Override
    public Query transform(Query query) {
        calls++;
        Query rewritten = delegate.transform(query);
        log.info("chatv3 queryRewrite call={} input={} output={}",
                calls, preview(query.text()), preview(rewritten.text()));
        return rewritten;
    }

    /** Reports how many transformations this request-local wrapper has performed. */
    public int callCount() {
        return calls;
    }

    /** Makes a one-line preview of at most 300 characters without changing the executed query. */
    private String preview(String text) {
        if (text == null || text.isBlank()) {
            return "";
        }
        String oneLine = text.replaceAll("\\s+", " ").trim();
        return oneLine.length() <= 300 ? oneLine : oneLine.substring(0, 300) + "...";
    }
}
