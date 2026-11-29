package neb.ai.embedding;

public record EncodedInput(
        long[] inputIds,
        long[] attentionMask,
        long[] tokenTypeIds
) {
}