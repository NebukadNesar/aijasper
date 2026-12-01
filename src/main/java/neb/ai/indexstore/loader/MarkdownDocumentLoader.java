package neb.ai.indexstore.loader;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

import neb.ai.indexstore.chunks.RawChunk;
import neb.ai.indexstore.DocumentType;
import org.springframework.stereotype.Component;

import neb.ai.configuration.RagProperties;

/**
 * Spring {@code @Component} registered into the loader pipeline for {@link DocumentType#MD}.
 */
@Component
public class MarkdownDocumentLoader extends AbstractDocumentLoader {

    public MarkdownDocumentLoader(RagProperties properties) {
        super(properties);
    }

    @Override
    public List<RawChunk> loadFile(Path filePath) throws IOException {
        Objects.requireNonNull(filePath, "filePath cannot be null");
        String sourceName = filePath.getFileName().toString();
        String rawMarkdown = Files.readString(filePath, StandardCharsets.UTF_8);
        String cleaned = cleanMarkdown(rawMarkdown);
        return chunkText(sourceName, 1, cleaned);
    }

    @Override
    public DocumentType documentType() {
        return DocumentType.MD;
    }

    private String cleanMarkdown(String markdown) {
        if (markdown == null || markdown.isBlank()) {
            return "";
        }
        return markdown
                .replaceAll("```[\\s\\S]*?```", " ")
                .replaceAll("^#{1,6}\\s+", "")
                .replaceAll("[*_`>#-]+", " ");
    }
}