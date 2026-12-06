package neb.ai.vectorstore;

import jakarta.annotation.PostConstruct;
import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.chunks.RetrievedChunk;
import neb.ai.indexstore.chunks.VectorChunk;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientResponseException;

import java.nio.charset.StandardCharsets;
import java.util.*;

@Component
public class QdrantVectorStore {

    private static final Logger log = LoggerFactory.getLogger(QdrantVectorStore.class);

    private final RestClient restClient;
    private final String collectionName;
    private final int vectorSize;

    public QdrantVectorStore(RagProperties properties) {
        Objects.requireNonNull(properties, "properties cannot be null");
        RagProperties.Qdrant qdrant = Objects.requireNonNull(
                properties.qdrant(),
                "qdrant properties cannot be null"
        );
        this.collectionName = qdrant.collectionName();
        this.vectorSize = qdrant.vectorSize();
        this.restClient = RestClient.builder()
                .baseUrl(qdrant.baseUrl())
                .build();
    }

    @PostConstruct
    public void ensureCollectionExists() {
        if (collectionExists()) {
            return;
        }
        Map<String, Object> body = Map.of(
                "vectors", Map.of(
                        "size", vectorSize,
                        "distance", "Dot"
                )
        );
        restClient.put()
                .uri("/collections/{collection}", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(body)
                .retrieve()
                .toBodilessEntity();
        log.info("Created Qdrant collection '{}' (size={}, distance=Dot)", collectionName, vectorSize);
    }

    public boolean existsBySourceName(String sourceName) {
        QdrantCountRequest request = QdrantCountRequest.forSourceName(sourceName);
        QdrantCountResponse response = restClient.post()
                .uri("/collections/{collection}/points/count", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(request)
                .retrieve()
                .body(QdrantCountResponse.class);

        return response != null
                && response.result() != null
                && response.result().count() > 0;
    }

    public void deleteBySourceName(String sourceName) {
        Map<String, Object> body = Map.of("filter", sourceNameFilter(sourceName));
        restClient.post()
                .uri("/collections/{collection}/points/delete?wait=true", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(body)
                .retrieve()
                .toBodilessEntity();
    }

    public void upsertChunks(List<VectorChunk> chunks) {
        if (chunks == null || chunks.isEmpty()) {
            return;
        }

        List points = chunks.stream()
                .map(this::toPointMap)
                .toList();

        restClient.put()
                .uri("/collections/{collection}/points?wait=true", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(Map.of("points", points))
                .retrieve()
                .toBodilessEntity();
    }

    public List<RetrievedChunk> search(float[] queryVector, int limit) {
        Map<String, Object> body = Map.of(
                "query", queryVector,
                "limit", limit,
                "with_payload", true
        );
        QdrantQueryResponse response = restClient.post()
                .uri("/collections/{collection}/points/query", collectionName)
                .contentType(MediaType.APPLICATION_JSON)
                .body(body)
                .retrieve()
                .body(QdrantQueryResponse.class);

        if (response == null
                || response.result() == null
                || response.result().points() == null) {
            return List.of();
        }

        return response.result().points().stream()
                .filter(point -> point.payload() != null)
                .map(point -> toRetrievedChunk(point.payload(), point.score()))
                .toList();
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

    private Map<String, Object> sourceNameFilter(String sourceName) {
        return Map.of(
                "must", List.of(
                        Map.of(
                                "key", "sourceName",
                                "match", Map.of("value", sourceName)
                        )
                )
        );
    }

    private Map<String, Object> toPointMap(VectorChunk chunk) {
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("sourceName", chunk.sourceName());
        payload.put("pageNumber", chunk.pageNumber());
        payload.put("chunkIndex", chunk.chunkIndex());
        payload.put("text", chunk.text());

        Map<String, Object> point = new LinkedHashMap<>();
        point.put("id", pointId(chunk));
        point.put("vector", chunk.embedding());
        point.put("payload", payload);
        return point;
    }

    private String pointId(VectorChunk chunk) {
        String key = chunk.sourceName() + ":" + chunk.pageNumber() + ":" + chunk.chunkIndex();
        return UUID.nameUUIDFromBytes(key.getBytes(StandardCharsets.UTF_8)).toString();
    }

    private RetrievedChunk toRetrievedChunk(Map<String, Object> payload, double score) {
        String sourceName = Objects.toString(payload.get("sourceName"), "");
        int pageNumber = toInt(payload.get("pageNumber"));
        int chunkIndex = toInt(payload.get("chunkIndex"));
        String text = Objects.toString(payload.get("text"), "");
        return new RetrievedChunk(sourceName, pageNumber, chunkIndex, text, score);
    }

    private int toInt(Object value) {
        return value instanceof Number number ? number.intValue() : 0;
    }
}