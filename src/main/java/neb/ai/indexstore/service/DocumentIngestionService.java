package neb.ai.indexstore.service;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.Stream;

import neb.ai.indexstore.DocumentType;
import org.springframework.stereotype.Service;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.chunks.DocumentChunk;
import neb.ai.indexstore.loader.AbstractDocumentLoader;

@Service
public class DocumentIngestionService {

    private final RagProperties properties;
    private final List<AbstractDocumentLoader> loaders;

    public DocumentIngestionService(
            RagProperties properties,
            List<AbstractDocumentLoader> loaders
    ) {
        this.properties = Objects.requireNonNull(properties, "properties cannot be null");
        Objects.requireNonNull(loaders, "loaders cannot be null");
        this.loaders = List.copyOf(loaders);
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
                    throw new UncheckedIOException("Failed to read document: " + file, e);
                }
            });
        }
        return allChunks;
    }

    public List<DocumentChunk> loadFile(Path file) throws IOException {
        if (file == null || !Files.isRegularFile(file)) {
            return List.of();
        }
        String fileName = file.getFileName().toString().toLowerCase();
        for (AbstractDocumentLoader loader : loaders) {
            if (matches(loader, fileName)) {
                return loader.loadFile(file);
            }
        }
        return List.of();
    }

    private boolean matches(AbstractDocumentLoader loader, String fileName) {
        if (loader == null || fileName == null) {
            return false;
        }

        int dotIndex = fileName.lastIndexOf('.');
        if (dotIndex < 0 || dotIndex == fileName.length() - 1) {
            return false;
        }

        String extension = fileName.substring(dotIndex + 1).toLowerCase();
        return DocumentType.fromExtension(extension)
                .map(type -> loader.documentType() == type)
                .orElse(false);
    }

    private Optional<AbstractDocumentLoader> findLoader(Path file) {
        return loaders.stream()
                .filter(loader -> loader.supportsPath(file))
                .findFirst();
    }


}