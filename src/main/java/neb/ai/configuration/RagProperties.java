package neb.ai.configuration;

import org.springframework.boot.context.properties.ConfigurationProperties;

import java.nio.file.Path;

@ConfigurationProperties(prefix = "rag")
public record RagProperties(
        StorageProperties storage,
        ChunkingProperties chunking,
        EmbeddingProperties embedding,
        RetrievalProperties retrieval,
        LlmProperties llm
) {

    public RagProperties {
        storage = storage != null ? storage : new StorageProperties(
                Path.of("../demo/AIJaper/docs"),
                Path.of("../demo/AIJaper/resources"),
                "aijasper-index.ragidx"
        );
        chunking = chunking != null ? chunking : new ChunkingProperties(180, 30);
        embedding = embedding != null ? embedding : new EmbeddingProperties(
                Path.of("../demo/AIJaper/models/model.onnx"),
                Path.of("../demo/AIJaper/models/vocab.txt"),
                256
        );
        retrieval = retrieval != null ? retrieval : new RetrievalProperties(4);
        llm = llm != null ? llm : new LlmProperties(
                "http://localhost:11434",
                "qwen3:8b",
                false,
                0.2,
                4096,
                400
        );
    }

    public record StorageProperties(
            Path documentsDir,
            Path indexDir,
            String indexFileName
    ) {
        public Path resolveIndexPath() {
            Path dir = indexDir != null ? indexDir : Path.of("../rag-apps/AIJaper/foreingresources");
            String file = (indexFileName != null && !indexFileName.isBlank())
                    ? indexFileName
                    : "aijasper-index.ragidx";
            return dir.resolve(file).normalize();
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