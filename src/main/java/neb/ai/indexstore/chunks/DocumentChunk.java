package neb.ai.indexstore.chunks;

public record DocumentChunk(
        String sourceName,
        int pageNumber,
        int chunkIndex,
        String text
) {}