package neb.ai.indexstore;

public record IndexedDocumentChunk(
        String sourceName,
        int pageNumber,
        int chunkIndex,
        String text,
        float[] embedding
) {
}
