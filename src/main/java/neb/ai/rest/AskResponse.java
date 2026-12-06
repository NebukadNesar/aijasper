package neb.ai.rest;

import java.util.List;

public record AskResponse(
        String question,
        String category,
        String answer,
        List<SourceReference> sources
) {
}