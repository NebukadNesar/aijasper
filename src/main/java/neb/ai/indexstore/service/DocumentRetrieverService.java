package neb.ai.indexstore.service;

import ai.onnxruntime.OrtException;
import neb.ai.configuration.RagProperties;
import neb.ai.embedding.EncodedInput;
import neb.ai.embedding.MiniLmEmbeddingService;
import neb.ai.embedding.TokenizerService;
import neb.ai.indexstore.chunks.IndexedDocumentChunk;
import neb.ai.indexstore.chunks.RetrievedChunk;
import neb.ai.similarity.SimilarityCalculator;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;

@Service
public class DocumentRetrieverService {

    private final TokenizerService tokenizer;
    private final MiniLmEmbeddingService embeddingService;
    private final int defaultTopK;

    public DocumentRetrieverService(
            TokenizerService tokenizer,
            MiniLmEmbeddingService embeddingService,
            RagProperties properties
    ) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer cannot be null");
        this.embeddingService = Objects.requireNonNull(embeddingService, "embeddingService cannot be null");
        Objects.requireNonNull(properties, "properties cannot be null");
        this.defaultTopK = Math.max(1, properties.retrieval().topK());
    }

    public List<RetrievedChunk> retrieveTopK(
            String question,
            List<IndexedDocumentChunk> indexedChunks
    ) throws OrtException {
        return retrieveTopK(question, indexedChunks, defaultTopK);
    }

    public List<RetrievedChunk> retrieveTopK(
            String question,
            List<IndexedDocumentChunk> indexedChunks,
            int topK
    ) throws OrtException {
        if (topK <= 0 || indexedChunks == null || indexedChunks.isEmpty()) {
            return List.of();
        }

        EncodedInput encodedQuestion = tokenizer.encode(question);
        float[] questionVector = embeddingService.embed(encodedQuestion);

        List<RetrievedChunk> scored = new ArrayList<>(indexedChunks.size());
        for (IndexedDocumentChunk chunk : indexedChunks) {
            float score = SimilarityCalculator.dotProduct(questionVector, chunk.embedding());
            scored.add(new RetrievedChunk(
                    chunk.sourceName(),
                    chunk.pageNumber(),
                    chunk.chunkIndex(),
                    chunk.text(),
                    score
            ));
        }

        scored.sort(Comparator.comparingDouble(RetrievedChunk::score).reversed());

        int limit = Math.min(topK, scored.size());
        return List.copyOf(scored.subList(0, limit));
    }

}