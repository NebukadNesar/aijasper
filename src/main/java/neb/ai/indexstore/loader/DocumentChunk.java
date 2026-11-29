package neb.ai.indexstore.loader;

public record DocumentChunk(
        String sourceName,
        int pageNumber,
        int chunkIndex,
        String text
) {}