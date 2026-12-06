package neb.ai.indexstore.service;

import neb.ai.configuration.RagProperties;
import neb.ai.embedding.EncodedInput;
import neb.ai.embedding.MiniLmEmbeddingService;
import neb.ai.embedding.TokenizerService;
import neb.ai.indexstore.DocumentType;
import neb.ai.indexstore.chunks.RawChunk;
import neb.ai.indexstore.chunks.VectorChunk;
import neb.ai.indexstore.loader.AbstractDocumentLoader;
import neb.ai.vectorstore.QdrantVectorStore;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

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

@Service
public class DocumentIngestionService {

    private static final Logger log = LoggerFactory.getLogger(DocumentIngestionService.class);

    private final RagProperties properties;
    private final List<AbstractDocumentLoader> loaders;
    private final TokenizerService tokenizerService;
    private final MiniLmEmbeddingService embeddingService;
    private final QdrantVectorStore qdrantVectorStore;

    public DocumentIngestionService(
            RagProperties properties,
            List<AbstractDocumentLoader> loaders,
            TokenizerService tokenizerService,
            MiniLmEmbeddingService embeddingService,
            QdrantVectorStore qdrantVectorStore
    ) {
        this.properties = Objects.requireNonNull(properties, "properties cannot be null");
        Objects.requireNonNull(loaders, "loaders cannot be null");
        this.loaders = List.copyOf(loaders);
        this.tokenizerService = Objects.requireNonNull(tokenizerService, "tokenizerService cannot be null");
        this.embeddingService = Objects.requireNonNull(embeddingService, "embeddingService cannot be null");
        this.qdrantVectorStore = Objects.requireNonNull(qdrantVectorStore, "qdrantVectorStore cannot be null");
    }

    public void syncAll() throws IOException {
        Path directory = properties.storage().documentsDir();
        if (directory == null || !Files.isDirectory(directory)) {
            return;
        }

        boolean reindex = properties.storage().reindex();
        List<Path> files = collectFiles(directory);

        for (Path file : files) {
            syncFile(file, reindex);
        }
    }

    public List<RawChunk> loadConfiguredDocuments() throws IOException {
        return loadDirectory(properties.storage().documentsDir());
    }

    public List<RawChunk> loadDirectory(Path directory) throws IOException {
        if (directory == null || !Files.isDirectory(directory)) {
            return List.of();
        }

        List<Path> files = collectFiles(directory);
        List<RawChunk> allChunks = new ArrayList<>();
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

    public List<RawChunk> loadFile(Path file) throws IOException {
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

    private void syncFile(Path file, boolean reindex) throws IOException {
        Optional<AbstractDocumentLoader> loaderOpt = findLoader(file);
        if (loaderOpt.isEmpty()) {
            return;
        }

        String sourceName = file.getFileName().toString();
        boolean exists = qdrantVectorStore.existsBySourceName(sourceName);

        if (!reindex && exists) {
            log.info("Skipping file (already in Qdrant, reindex=false): {}", sourceName);
            return;
        }

        if (reindex && exists) {
            log.info("Reindexing file, deleting old points first: {}", sourceName);
            qdrantVectorStore.deleteBySourceName(sourceName);
        }

        List<RawChunk> rawChunks = loaderOpt.get().loadFile(file);
        if (rawChunks.isEmpty()) {
            return;
        }

        List<VectorChunk> vectorChunks = new ArrayList<>(rawChunks.size());
        for (RawChunk rawChunk : rawChunks) {
            EncodedInput encoded = tokenizerService.encode(rawChunk.text());
            float[] vector = embeddingService.embed(encoded);
            vectorChunks.add(new VectorChunk(
                    rawChunk.sourceName(),
                    rawChunk.pageNumber(),
                    rawChunk.chunkIndex(),
                    rawChunk.text(),
                    vector
            ));
        }

        qdrantVectorStore.upsertChunks(vectorChunks);
        log.info("Upserted {} chunks to Qdrant for {}", vectorChunks.size(), sourceName);
    }

    private List<Path> collectFiles(Path directory) throws IOException {
        try (Stream<Path> walk = Files.walk(directory)) {
            return walk
                    .filter(Files::isRegularFile)
                    .sorted(Comparator.naturalOrder())
                    .toList();
        }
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