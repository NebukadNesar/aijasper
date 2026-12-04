package neb.ai.vectorstore;

public record QdrantCountResponse(QdrantCountResult result) {
    public record QdrantCountResult(long count) {
    }
}

