package neb.ai.indexstore.chunks;

/**
 * Embedding Vector added chunks
 *
 * @param sourceName
 * @param pageNumber
 * @param chunkIndex
 * @param text
 * @param embedding
 */
public record VectorChunk(
        String sourceName,
        int pageNumber,
        int chunkIndex,
        String text,
        float[] embedding
) {
}
