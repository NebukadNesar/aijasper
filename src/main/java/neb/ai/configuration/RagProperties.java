package neb.ai.configuration;

import java.nio.file.Path;
import java.util.Objects;
import org.springframework.boot.context.properties.ConfigurationProperties;

@ConfigurationProperties(prefix = "rag")
public record RagProperties(
        StorageProperties storage,
        ChunkingProperties chunking,
        EmbeddingProperties embedding,
        RetrievalProperties retrieval,
        LlmProperties llm
) {

    public record StorageProperties(
            Path documentsDir,
            Path indexDir,
            boolean reindex
    ) {
        public Path resolveIndexPath(Path sourceFile) {
            Objects.requireNonNull(sourceFile, "sourceFile must not be null");
            Objects.requireNonNull(indexDir, "indexDir must not be null");
            String safeFileName = sourceFile.getFileName().toString()
                    .replaceAll("[^a-zA-Z0-9._-]", "_");
            return indexDir.resolve(safeFileName + ".ragidx").normalize();
        }
    }

    public record ChunkingProperties(
            int wordsPerChunk,
            int overlap
    ) {
    }

    public record EmbeddingProperties(
            Path modelPath,
            Path vocabPath,
            int maxSeqLength
    ) {
    }

    public record RetrievalProperties(
            int topK
    ) {
    }

    public record LlmProperties(
            String baseUrl,
            String model,
            boolean think,
            double temperature,
            int numCtx,
            int numPredict
    ) {
    }
}