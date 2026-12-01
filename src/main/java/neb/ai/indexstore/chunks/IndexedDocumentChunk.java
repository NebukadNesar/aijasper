package neb.ai.indexstore.chunks;

public record IndexedDocumentChunk(
        String sourceName,
        int pageNumber,
        int chunkIndex,
        String text,
        float[] embedding
) {
}
