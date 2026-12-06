package neb.ai.rest;


public record SourceReference(
        String sourceName,
        int pageNumber,
        int chunkIndex,
        double score
) {}
