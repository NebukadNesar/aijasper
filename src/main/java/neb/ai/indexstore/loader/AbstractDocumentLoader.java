package neb.ai.indexstore.loader;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.Stream;
import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.DocumentType;
import neb.ai.indexstore.chunks.DocumentChunk;

public abstract class AbstractDocumentLoader {

    protected final RagProperties properties;

    protected AbstractDocumentLoader(RagProperties properties) {
        this.properties = Objects.requireNonNull(properties, "properties must not be null");
    }

    public abstract DocumentType documentType();

    public abstract List<DocumentChunk> loadFile(Path filePath) throws IOException;

    public boolean supportsType(DocumentType type) {
        return type != null && documentType() == type;
    }

    public boolean supportsPath(Path path) {
        if (path == null || path.getFileName() == null) {
            return false;
        }
        return supportsFileName(path.getFileName().toString());
    }

    public boolean supportsFileName(String fileName) {
        if (fileName == null || fileName.isBlank()) {
            return false;
        }
        int dotIndex = fileName.lastIndexOf('.');
        if (dotIndex < 0 || dotIndex == fileName.length() - 1) {
            return false;
        }
        String extension = fileName.substring(dotIndex + 1).toLowerCase(Locale.ROOT);
        Optional<DocumentType> type = DocumentType.fromExtension(extension);
        return type.isPresent() && supportsType(type.get());
    }

    public List<DocumentChunk> loadDirectory(Path directory) throws IOException {
        if (directory == null || !Files.isDirectory(directory)) {
            return List.of();
        }

        List<Path> files;
        try (Stream<Path> stream = Files.walk(directory)) {
            files = stream
                    .filter(Files::isRegularFile)
                    .filter(this::supportsPath)
                    .sorted()
                    .toList();
        }

        List<DocumentChunk> chunks = new ArrayList<>();
        for (Path file : files) {
            chunks.addAll(loadFile(file));
        }
        return chunks;
    }

    protected List<DocumentChunk> chunkText(String sourceName, int pageNumber, String rawText) {
        String normalized = normalizeWhitespace(rawText);
        if (normalized.isBlank()) {
            return List.of();
        }

        int wordsPerChunk = Math.max(1, properties.chunking().wordsPerChunk());
        int overlap = Math.max(0, Math.min(properties.chunking().overlap(), wordsPerChunk - 1));
        int step = Math.max(1, wordsPerChunk - overlap);

        String[] words = normalized.split("\\s+");
        List<DocumentChunk> result = new ArrayList<>();
        int chunkIndex = 0;

        for (int start = 0; start < words.length; start += step) {
            int end = Math.min(words.length, start + wordsPerChunk);
            String text = String.join(" ", Arrays.copyOfRange(words, start, end));
            result.add(new DocumentChunk(sourceName, pageNumber, chunkIndex++, text));
            if (end == words.length) {
                break;
            }
        }
        return result;
    }

    protected String normalizeWhitespace(String text) {
        return text == null ? "" : text.replaceAll("\\s+", " ").trim();
    }
}