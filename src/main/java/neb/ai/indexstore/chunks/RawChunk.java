package neb.ai.indexstore.chunks;


/**
 * RawChunk data from the initial document to be indexed.
 *
 * @param sourceName
 * @param pageNumber
 * @param chunkIndex
 * @param text
 */
public record RawChunk(
        String sourceName,
        int pageNumber,
        int chunkIndex,
        String text
) {
}