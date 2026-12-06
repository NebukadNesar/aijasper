package neb.ai.indexstore.service;

import neb.ai.embedding.EncodedInput;
import neb.ai.embedding.MiniLmEmbeddingService;
import neb.ai.embedding.TokenizerService;
import neb.ai.indexstore.chunks.RetrievedChunk;
import neb.ai.vectorstore.QdrantVectorStore;
import org.springframework.stereotype.Service;

import java.util.Collections;
import java.util.List;
import java.util.Objects;

@Service
public class DocumentRetrieverService {

    private final TokenizerService tokenizer;
    private final MiniLmEmbeddingService embeddingService;
    private final QdrantVectorStore qdrantVectorStore;

    public DocumentRetrieverService(
            TokenizerService tokenizer,
            MiniLmEmbeddingService embeddingService,
            QdrantVectorStore qdrantVectorStore
    ) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer cannot be null");
        this.embeddingService = Objects.requireNonNull(embeddingService, "embeddingService cannot be null");
        this.qdrantVectorStore = Objects.requireNonNull(qdrantVectorStore, "qdrantVectorStore cannot be null");
    }

    public List<RetrievedChunk> retrieveTopK(String question, int topK) {
        if (question == null || question.isBlank()) {
            throw new IllegalArgumentException("question cannot be null or blank");
        }
        if (topK <= 0) {
            throw new IllegalArgumentException("topK must be positive");
        }
        try {
            EncodedInput encodedQuestion = tokenizer.encode(question);
            float[] queryVector = embeddingService.embed(encodedQuestion);
            return qdrantVectorStore.search(queryVector, topK);
        } catch (Exception e) {
            return Collections.emptyList();
        }

    }
}