package neb.ai.indexstore;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.loader.DocumentChunk;
import org.springframework.stereotype.Service;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.stream.Stream;

@Service
public class DocumentIngestionService {

    private final RagProperties properties;
    private final List<AbstractDocumentLoader> loaders;

    public DocumentIngestionService(RagProperties properties, List<AbstractDocumentLoader> loaders) {
        this.properties = properties;
        this.loaders = loaders;
    }

    public List<DocumentChunk> loadConfiguredDocuments() throws IOException {
        return loadDirectory(properties.storage().documentsDir());
    }

    public List<DocumentChunk> loadDirectory(Path directory) throws IOException {
        if (directory == null || !Files.isDirectory(directory)) {
            return List.of();
        }

        List<Path> files;
        try (Stream<Path> walk = Files.walk(directory)) {
            files = walk
                    .filter(Files::isRegularFile)
                    .sorted(Comparator.naturalOrder())
                    .toList();
        }

        List<DocumentChunk> allChunks = new ArrayList<>();
        for (Path file : files) {
            findLoader(file).ifPresent(loader -> {
                try {
                    allChunks.addAll(loader.loadFile(file));
                } catch (IOException e) {
                    throw new RuntimeException("Failed to read document: " + file, e);
                }
            });
        }
        return allChunks;
    }

    private java.util.Optional<AbstractDocumentLoader> findLoader(Path file) {
        return loaders.stream()
                .filter(loader -> loader.supports(file))
                .findFirst();
    }
}