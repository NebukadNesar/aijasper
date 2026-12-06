package neb.ai.rag;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.chunks.RetrievedChunk;
import neb.ai.indexstore.service.DocumentIngestionService;
import neb.ai.indexstore.service.DocumentRetrieverService;
import org.springframework.boot.CommandLineRunner;
import org.springframework.stereotype.Component;

import java.time.LocalDateTime;
import java.util.List;
import java.util.Objects;

@Component
public class RagPipelineRunner /*implements CommandLineRunner*/ {

    private final RagProperties properties;
    private final DocumentIngestionService documentIngestionService;
    private final DocumentRetrieverService retriever;
    private final RagAnswerService ragAnswerService;

    public RagPipelineRunner(
            RagProperties properties,
            DocumentIngestionService documentIngestionService,
            DocumentRetrieverService retriever,
            RagAnswerService ragAnswerService
    ) {
        this.properties = Objects.requireNonNull(properties, "properties cannot be null");
        this.documentIngestionService = Objects.requireNonNull(
                documentIngestionService,
                "documentIngestionService cannot be null"
        );
        this.retriever = Objects.requireNonNull(retriever, "retriever cannot be null");
        this.ragAnswerService = Objects.requireNonNull(ragAnswerService, "ragAnswerService cannot be null");
    }

    //@Override
    public void run(String... args) throws Exception {
        String question = "Who is Software Engineer";

        // 1. Belgeleri Qdrant ile senkronize et (reindex=false ise mevcut dosyalar atlanır)
        documentIngestionService.syncAll();

        // 2. Soruyu embed edip doğrudan Qdrant üzerinden en yakın top-k parçaları getir
        List<RetrievedChunk> topChunks = retriever.retrieveTopK(
                question,
                properties.retrieval().topK()
        );

        System.out.println("#1 = " + LocalDateTime.now());
        System.out.println("=== BULUNAN KAYNAK PARÇALAR ===");
        for (RetrievedChunk chunk : topChunks) {
            System.out.printf(
                    "Kaynak: %s | Sayfa: %d | Chunk: %d | Skor: %.4f%nText: %s%n---%n",
                    chunk.sourceName(),
                    chunk.pageNumber(),
                    chunk.chunkIndex(),
                    chunk.score(),
                    chunk.text()
            );
        }

        // 3. Seçilen parçaları bağlam olarak verip cevap üret
        System.out.println(" --- Answering --- ");
        String finalAnswer = ragAnswerService.answer(question, topChunks);

        System.out.println("#2 = " + LocalDateTime.now());
        System.out.println("\n=== LLM CEVABI ===");
        System.out.println(finalAnswer);
    }
}