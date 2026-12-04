package neb.ai.indexstore.chunks;

public record RetrievedChunk(
            String sourceName,
            int pageNumber,
            int chunkIndex,
            String text,
            double score
    ) {
    }