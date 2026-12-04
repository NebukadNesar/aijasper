package neb.ai.vectorstore;

import java.util.List;

public record QdrantCountRequest(QdrantFilter filter, boolean exact ) {
    public static QdrantCountRequest forSourceName(String sourceName) {
        return new QdrantCountRequest(QdrantFilter.bySourceName(sourceName), true);
    }

    public record QdrantFilter(List<QdrantFieldCondition> must ) {
        public static QdrantFilter bySourceName(String sourceName) {
            return new QdrantFilter(List.of(
                    new QdrantFieldCondition("sourceName", new QdrantMatchValue(sourceName))
            ));
        }
    }

    public record QdrantFieldCondition(
            String key,
            QdrantMatchValue match
    ) {
    }

    public record QdrantMatchValue(
            String value
    ) {
    }
}