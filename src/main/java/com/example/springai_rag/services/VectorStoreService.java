package com.example.springai_rag.services;

import com.example.springai_rag.db.ListData;
import com.example.springai_rag.db.PdfData;
import com.example.springai_rag.ingestion.SemanticChunkingService;
import com.example.springai_rag.repositories.VectorDocumentRepository;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.List;

/**
 * Supplies the fixed text/PDF teaching exercises and the manual chat example's similarity search.
 * FileIngestionService handles uploaded files instead. Keeping sample ingestion here makes the
 * difference between classpath examples and user-provided content visible to learners.
 */
@Service
public class VectorStoreService {
    private final VectorStore vectorStore;
    private final VectorDocumentRepository repository;
    private final SemanticChunkingService semanticChunking;
    private final PdfData pdfData;

    /** Receives search/storage boundaries, the sample PDF reader, and the semantic chunking strategy. */
    public VectorStoreService(VectorStore vectorStore, VectorDocumentRepository repository,
                              SemanticChunkingService semanticChunking, PdfData pdfData) {
        this.vectorStore = vectorStore;
        this.repository = repository;
        this.semanticChunking = semanticChunking;
        this.pdfData = pdfData;
    }

    /** Converts built-in strings to documents and replaces only the list-data sample source. */
    public void saveSampleData() {
        List<Document> documents = new ArrayList<>();
        for (String text : ListData.getData()) {
            documents.add(Document.builder().text(text)
                    .metadata("source", "list-data").metadata("index", documents.size()).build());
        }
        repository.replaceSource("list-data", documents);
    }

    /**
     * Read native PDF text, group sentences by meaning, and replace this sample's stored chunks.
     * Question-specific reranking happens later in RagChatService.answerWithAdvancedRetrieval.
     * Embedding/chunking failures occur before replacement, preserving the previous sample data.
     */
    public void saveSamplePdf() {
        List<Document> chunks = semanticChunking.chunk(pdfData.loadPdf());
        if (chunks.isEmpty()) {
            throw new IllegalStateException("Sample PDF contains no extractable text; existing data was not replaced");
        }
        for (Document chunk : chunks) {
            chunk.getMetadata().put("source", "sample1.pdf");
            chunk.getMetadata().put("file_name", "sample1.pdf");
        }
        repository.replaceSource("sample1.pdf", chunks);
    }

    /**
     * Retrieves up to three candidates with vector similarity at least 0.6 for the manual chat route.
     * This is semantic retrieval, not semantic chunking or LLM reranking; it searches all stored sources.
     */
    public List<Document> search(String question) {
        return vectorStore.similaritySearch(SearchRequest.builder()
                .query(question).topK(3).similarityThreshold(0.6).build());
    }
}
