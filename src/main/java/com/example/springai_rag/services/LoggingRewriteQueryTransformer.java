package com.example.springai_rag.services;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.preretrieval.query.transformation.QueryTransformer;

public class LoggingRewriteQueryTransformer implements QueryTransformer {

    private static final Logger log = LoggerFactory.getLogger(LoggingRewriteQueryTransformer.class);

    private final QueryTransformer delegate;
    private int calls;

    public LoggingRewriteQueryTransformer(QueryTransformer delegate) {
        this.delegate = delegate;
    }

    @Override
    public Query transform(Query query) {
        calls++;
        Query rewritten = delegate.transform(query);
        log.info("chatv3 queryRewrite call={} input={} output={}",
                calls, preview(query.text()), preview(rewritten.text()));
        return rewritten;
    }

    public int callCount() {
        return calls;
    }

    private String preview(String text) {
        if (text == null || text.isBlank()) {
            return "";
        }
        String oneLine = text.replaceAll("\\s+", " ").trim();
        return oneLine.length() <= 300 ? oneLine : oneLine.substring(0, 300) + "...";
    }
}
