package neb.ai.indexstore.loader;

public record RetrievedChunk(
            String sourceName,
            int pageNumber,
            int chunkIndex,
            String text,
            float score
    ) {
    }