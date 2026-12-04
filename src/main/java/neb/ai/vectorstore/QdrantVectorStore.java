package neb.ai.vectorstore;

import jakarta.annotation.PostConstruct;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.chunks.RetrievedChunk;
import neb.ai.indexstore.chunks.VectorChunk;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientResponseException;

@Component
public class QdrantVectorStore {

    private final RestClient restClient;
    private final String collectionName;
    private final int vectorSize;

    public QdrantVectorStore(RagProperties properties) {
        this.collectionName = properties.qdrant().collectionName();
        this.vectorSize = properties.qdrant().vectorSize();
        this.restClient = RestClient.builder()
                .baseUrl(properties.qdrant().baseUrl())
                .build();
    }

    @PostConstruct
    public void ensureCollection() {
        if (collectionExists()) {
            return;
        }
        CreateCollectionRequest request = new CreateCollectionRequest(
                new VectorConfig(vectorSize, "Dot")
        );
        restClient.put()
                .uri("/collections/{collection}", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .toBodilessEntity();
    }

    public boolean existsBySourceName(String sourceName) {
        CountRequest request = CountRequest.forSourceName(sourceName);
        CountResponse response = restClient.post()
                .uri("/collections/{collection}/points/count", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .body(CountResponse.class);

        return response != null
                && response.result() != null
                && response.result().count() > 0;
    }

    public void deleteBySourceName(String sourceName) {
        DeleteRequest request = DeleteRequest.forSourceName(sourceName);
        restClient.post()
                .uri("/collections/{collection}/points/delete?wait=true", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .toBodilessEntity();
    }

    public void upsertChunks(List<VectorChunk> chunks) {
        if (chunks == null || chunks.isEmpty()) {
            return;
        }

        List<PointStruct> points = new ArrayList<>(chunks.size());
        for (VectorChunk chunk : chunks) {
            points.add(new PointStruct(
                    pointId(chunk),
                    chunk.embedding(),
                    new ChunkPayload(
                            chunk.sourceName(),
                            chunk.pageNumber(),
                            chunk.chunkIndex(),
                            chunk.text()
                    )
            ));
        }

        restClient.put()
                .uri("/collections/{collection}/points?wait=true", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(new UpsertRequest(points))
                .retrieve()
                .toBodilessEntity();
    }

    public List<RetrievedChunk> search(float[] queryVector, int limit) {
        QueryRequest request = new QueryRequest(queryVector, limit, true);
        QueryResponse response = restClient.post()
                .uri("/collections/{collection}/points/query", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .body(QueryResponse.class);

        if (response == null
                || response.result() == null
                || response.result().points() == null) {
            return List.of();
        }

        List<RetrievedChunk> results = new ArrayList<>(response.result().points().size());
        for (ScoredPoint point : response.result().points()) {
            ChunkPayload payload = point.payload();
            if (payload == null) {
                continue;
            }
            results.add(new RetrievedChunk(
                    payload.sourceName(),
                    payload.pageNumber(),
                    payload.chunkIndex(),
                    payload.text(),
                    point.score()
            ));
        }
        return results;
    }

    private boolean collectionExists() {
        try {
            restClient.get()
                    .uri("/collections/{collection}", collectionName)
                    .retrieve()
                    .toBodilessEntity();
            return true;
        } catch (RestClientResponseException ex) {
            if (ex.getStatusCode().value() == 404) {
                return false;
            }
            throw ex;
        }
    }

    private String pointId(VectorChunk chunk) {
        String key = chunk.sourceName() + ":" + chunk.pageNumber() + ":" + chunk.chunkIndex();
        return UUID.nameUUIDFromBytes(key.getBytes(StandardCharsets.UTF_8)).toString();
    }

    private record CreateCollectionRequest(VectorConfig vectors) {}

    private record VectorConfig(int size, String distance) {}

    private record ChunkPayload(String sourceName, int pageNumber, int chunkIndex, String text) {}

    private record PointStruct(String id, float[] vector, ChunkPayload payload) {}

    private record UpsertRequest(List<PointStruct> points) {}

    private record SourceNameFilter(List<FieldMatch> must) {
        static SourceNameFilter of(String sourceName) {
            return new SourceNameFilter(List.of(
                    new FieldMatch("sourceName", new KeywordMatch(sourceName))
            ));
        }
    }

    private record FieldMatch(String key, KeywordMatch match) {}

    private record KeywordMatch(String value) {}

    private record CountRequest(SourceNameFilter filter, boolean exact) {
        static CountRequest forSourceName(String sourceName) {
            return new CountRequest(SourceNameFilter.of(sourceName), true);
        }
    }

    private record CountResponse(CountResult result) {}

    private record CountResult(long count) {}

    private record DeleteRequest(SourceNameFilter filter) {
        static DeleteRequest forSourceName(String sourceName) {
            return new DeleteRequest(SourceNameFilter.of(sourceName));
        }
    }

    private record QueryRequest(float[] query, int limit, boolean with_payload) {}

    private record QueryResponse(QueryResult result) {}

    private record QueryResult(List<ScoredPoint> points) {}

    private record ScoredPoint(double score, ChunkPayload payload) {}
}