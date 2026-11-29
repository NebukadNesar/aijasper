package neb.ai.indexstore;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.loader.DocumentChunk;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;

public abstract class AbstractDocumentLoader {

    protected final RagProperties properties;

    protected AbstractDocumentLoader(RagProperties properties) {
        this.properties = properties;
    }

    public abstract boolean supports(Path path);

    public abstract List<DocumentChunk> loadFile(Path filePath) throws IOException;

    public List<DocumentChunk> loadDirectory(Path directory) throws IOException {
        if (directory == null || !Files.isDirectory(directory)) {
            return List.of();
        }

        List<Path> files;
        try (var stream = Files.walk(directory)) {
            files = stream
                    .filter(Files::isRegularFile)
                    .filter(this::supports)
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

    protected boolean hasExtension(Path path, String extension) {
        if (path == null || path.getFileName() == null || extension == null || extension.isBlank()) {
            return false;
        }
        String normalizedExt = extension.startsWith(".")
                ? extension.toLowerCase(Locale.ROOT)
                : ("." + extension).toLowerCase(Locale.ROOT);
        return path.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(normalizedExt);
    }
}