package neb.ai.vectorstore;

import java.util.List;
import java.util.Map;

public record QdrantQueryResponse(QdrantQueryResult result) {
    public record QdrantQueryResult(List<QdrantScoredPoint> points) {
    }

    public record QdrantScoredPoint(Object id, double score, Map<String, Object> payload) {
    }
}