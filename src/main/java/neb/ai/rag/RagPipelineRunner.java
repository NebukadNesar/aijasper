package neb.ai.rag;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.IndexStore;
import neb.ai.indexstore.IndexedDocumentChunk;
import neb.ai.indexstore.loader.DocumentRetriever;
import neb.ai.indexstore.loader.RetrievedChunk;
import org.springframework.boot.CommandLineRunner;
import org.springframework.stereotype.Component;

import java.util.List;
import java.util.Objects;

@Component
public class RagPipelineRunner implements CommandLineRunner {

    private final RagProperties properties;
    private final IndexStore indexStore;
    private final DocumentRetriever retriever;
    private final RagAnswerService ragAnswerService;

    public RagPipelineRunner(
            RagProperties properties,
            IndexStore indexStore,
            DocumentRetriever retriever,
            RagAnswerService ragAnswerService
    ) {
        this.properties = Objects.requireNonNull(properties, "properties cannot be null");
        this.indexStore = Objects.requireNonNull(indexStore, "indexStore cannot be null");
        this.retriever = Objects.requireNonNull(retriever, "retriever cannot be null");
        this.ragAnswerService = Objects.requireNonNull(ragAnswerService, "ragAnswerService cannot be null");
    }

    @Override
    public void run(String... args) throws Exception {
        String question = "What is an embedding and how is it used in neural networks?";

        // 1. İndeksi yükle veya belgelerden (.pdf / .docx) sıfırdan oluştur
        List<IndexedDocumentChunk> indexedChunks = indexStore.loadOrBuild();

        // 2. Soruya en yakın top-k parçaları getir
        List<RetrievedChunk> topChunks = retriever.retrieveTopK(
                question,
                indexedChunks,
                properties.retrieval().topK()
        );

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

        System.out.println("\n=== LLM CEVABI ===");
        System.out.println(finalAnswer);
    }
}