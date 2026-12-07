package neb.ai.rest;

import neb.ai.indexstore.chunks.RetrievedChunk;
import neb.ai.indexstore.service.DocumentRetrieverService;
import neb.ai.rag.RagAnswerService;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.CrossOrigin;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.server.ResponseStatusException;

import java.io.IOException;
import java.util.List;
import java.util.Objects;

@RestController
@RequestMapping("/api/rag")
@CrossOrigin(origins = "*")
public class RagController {

    private final DocumentRetrieverService retrieverService;
    private final RagAnswerService ragAnswerService;

    public RagController(DocumentRetrieverService retrieverService, RagAnswerService ragAnswerService) {
        this.retrieverService = Objects.requireNonNull(retrieverService, "retrieverService cannot be null");
        this.ragAnswerService = Objects.requireNonNull(ragAnswerService, "ragAnswerService cannot be null");
    }

    @GetMapping("/check")
    public String ok() {
        return "Ok.";
    }

    @GetMapping("/search")
    public List<SourceReference> searchOnly(@RequestParam String question, @RequestParam(defaultValue = "5") int topK) {
        String normalizedQuestion = requireNonBlank(question);
        int safeTopK = topK > 0 ? topK : 5;

        return retrieverService.retrieveTopK(normalizedQuestion, safeTopK).stream()
                .map(this::toSourceReference)
                .toList();
    }

    @GetMapping("/query")
    public ResponseEntity<AskResponse> askByQuery(
            @RequestParam String question,
            @RequestParam(required = false) Integer topK,
            @RequestParam(required = false) String category
    ) throws IOException, InterruptedException {
        AskRequest request = new AskRequest(question, topK, category);
        System.out.println("request = " + request);
        return ask(request);
    }

    @PostMapping("/ask")
    private ResponseEntity<AskResponse> ask(@RequestBody AskRequest request) throws IOException, InterruptedException {
        if (request == null) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "Request body cannot be null");
        }

        String normalizedQuestion = requireNonBlank(request.question());
        int topK = request.topK();

        List<RetrievedChunk> chunks = retrieverService.retrieveTopK(normalizedQuestion, topK);

        String answer = ragAnswerService.answer(normalizedQuestion, chunks);

        List<SourceReference> sources = chunks.stream()
                .map(this::toSourceReference)
                .limit(3)
                .toList();

        AskResponse response = new AskResponse(
                normalizedQuestion,
                request.category(),
                answer,
                sources
        );
        return ResponseEntity.ok(response);
    }

    private String requireNonBlank(String value) {
        if (value == null || value.isBlank()) {
            throw new ResponseStatusException(HttpStatus.BAD_REQUEST, "question cannot be blank");
        }
        return value.trim();
    }

    private SourceReference toSourceReference(RetrievedChunk chunk) {
        return new SourceReference(
                chunk.sourceName(),
                chunk.pageNumber(),
                chunk.chunkIndex(),
                chunk.score()
        );
    }

}