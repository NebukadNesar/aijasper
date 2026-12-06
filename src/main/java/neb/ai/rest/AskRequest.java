package neb.ai.rest;

public record AskRequest(
        String question,
        Integer topK,
        String category
) {
}