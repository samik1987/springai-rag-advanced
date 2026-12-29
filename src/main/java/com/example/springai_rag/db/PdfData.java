package com.example.springai_rag.db;

import org.springframework.ai.document.Document;
import org.springframework.ai.reader.ExtractedTextFormatter;
import org.springframework.ai.reader.pdf.PagePdfDocumentReader;
import org.springframework.ai.reader.pdf.config.PdfDocumentReaderConfig;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.Resource;
import org.springframework.stereotype.Component;

import java.util.List;

/**
 * Reads native text from the classpath PDF used by /savepdfdata. It normally creates one Document
 * per PDF page. It does not perform OCR or visual analysis; uploaded PDFs use PdfContentExtractor.
 */
@Component
public class PdfData {

    private final Resource pdfResource;

    /** Spring resolves the bundled sample1.pdf to a Resource; no file is parsed during construction. */
    public PdfData(@Value("classpath:sample1.pdf") Resource pdfResource) {
        this.pdfResource = pdfResource;
    }

    /** Text-only classpath example. Multimodal uploads use PdfContentExtractor instead. */
    public List<Document> loadPdf() {
        return loadPdf(pdfResource);
    }

    /**
     * Extracts text and page metadata with Spring AI's page reader.
     * The formatter controls extracted text formatting, not token or semantic chunk boundaries.
     */
    public List<Document> loadPdf(Resource resource) {
        var pdfReader = new PagePdfDocumentReader(resource,
                PdfDocumentReaderConfig.builder()
                        .withPageExtractedTextFormatter(ExtractedTextFormatter.builder().build())
                        .build()
        );
        return pdfReader.read();
    }
}
