package neb.ai.indexstore;

import ai.onnxruntime.OrtException;
import neb.ai.configuration.RagProperties;
import neb.ai.embedding.EncodedInput;
import neb.ai.embedding.MiniLmEmbeddingService;
import neb.ai.embedding.TokenizerService;
import neb.ai.indexstore.loader.DocumentChunk;
import org.springframework.stereotype.Component;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

@Component
public class IndexStore {

    private static final int MAGIC = 0x52414749; // "RAGI"
    private static final int VERSION = 2;

    private final RagProperties properties;
    private final DocumentIngestionService ingestionService;
    private final MiniLmEmbeddingService embeddingService;
    private final TokenizerService tokenizerService;

    public IndexStore(
            RagProperties properties,
            DocumentIngestionService ingestionService,
            MiniLmEmbeddingService embeddingService,
            TokenizerService tokenizerService
    ) {
        this.properties = Objects.requireNonNull(properties, "properties cannot be null");
        this.ingestionService = Objects.requireNonNull(ingestionService, "ingestionService cannot be null");
        this.embeddingService = Objects.requireNonNull(embeddingService, "embeddingService cannot be null");
        this.tokenizerService = Objects.requireNonNull(tokenizerService, "tokenizerService cannot be null");
    }

    public Path getIndexPath() {
        return properties.storage().resolveIndexPath();
    }

    public List<IndexedDocumentChunk> loadOrBuild() throws IOException, OrtException {
        Path targetPath = getIndexPath();
        if (exists(targetPath)) {
            return load(targetPath);
        }

        List<DocumentChunk> chunks = ingestionService.loadDirectory(properties.storage().documentsDir());
        List<IndexedDocumentChunk> indexedChunks = new ArrayList<>(chunks.size());
        for (DocumentChunk chunk : chunks) {
            EncodedInput encodedChunk = tokenizerService.encode(chunk.text());
            float[] embedding = embeddingService.embed(encodedChunk);
            indexedChunks.add(new IndexedDocumentChunk(
                    chunk.sourceName(),
                    chunk.pageNumber(),
                    chunk.chunkIndex(),
                    chunk.text(),
                    embedding
            ));
        }

        save(targetPath, indexedChunks);
        return List.copyOf(indexedChunks);
    }

    public void save(Path indexPath, List<IndexedDocumentChunk> chunks) throws IOException {
        Objects.requireNonNull(indexPath, "indexPath cannot be null");
        Objects.requireNonNull(chunks, "chunks cannot be null");

        Path normalizedPath = indexPath.normalize();
        Path parent = normalizedPath.toAbsolutePath().getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }

        try (DataOutputStream out = new DataOutputStream(
                new BufferedOutputStream(Files.newOutputStream(normalizedPath)))) {
            out.writeInt(MAGIC);
            out.writeInt(VERSION);
            out.writeInt(chunks.size());

            for (IndexedDocumentChunk chunk : chunks) {
                String sourceName = chunk.sourceName() != null ? chunk.sourceName() : "unknown";
                byte[] sourceBytes = sourceName.getBytes(StandardCharsets.UTF_8);
                out.writeInt(sourceBytes.length);
                out.write(sourceBytes);

                out.writeInt(chunk.pageNumber());
                out.writeInt(chunk.chunkIndex());

                byte[] textBytes = chunk.text().getBytes(StandardCharsets.UTF_8);
                out.writeInt(textBytes.length);
                out.write(textBytes);

                float[] embedding = chunk.embedding();
                Objects.requireNonNull(embedding, "chunk embedding cannot be null");
                out.writeInt(embedding.length);
                for (float value : embedding) {
                    out.writeFloat(value);
                }
            }
            out.flush();
        }
    }

    public List<IndexedDocumentChunk> load(Path indexPath) throws IOException {
        Objects.requireNonNull(indexPath, "indexPath cannot be null");
        Path normalizedPath = indexPath.normalize();
        if (!Files.isRegularFile(normalizedPath)) {
            throw new IOException("Index file not found: " + normalizedPath);
        }

        try (DataInputStream in = new DataInputStream(
                new BufferedInputStream(Files.newInputStream(normalizedPath)))) {
            int magic = in.readInt();
            if (magic != MAGIC) {
                throw new IOException("Invalid index file magic header in: " + normalizedPath);
            }

            int version = in.readInt();
            if (version != VERSION) {
                throw new IOException("Unsupported index version: " + version);
            }

            int chunkCount = in.readInt();
            if (chunkCount < 0) {
                throw new IOException("Corrupt chunk count in index: " + chunkCount);
            }

            List<IndexedDocumentChunk> chunks = new ArrayList<>(chunkCount);
            for (int i = 0; i < chunkCount; i++) {
                int sourceLength = in.readInt();
                if (sourceLength < 0) {
                    throw new IOException("Corrupt sourceName length at chunk #" + i);
                }
                String sourceName = new String(readExactBytes(in, sourceLength, i), StandardCharsets.UTF_8);

                int pageNumber = in.readInt();
                int chunkIndex = in.readInt();

                int textLength = in.readInt();
                if (textLength < 0) {
                    throw new IOException("Corrupt text length at chunk #" + i);
                }
                String text = new String(readExactBytes(in, textLength, i), StandardCharsets.UTF_8);

                int embeddingLength = in.readInt();
                if (embeddingLength < 0) {
                    throw new IOException("Corrupt embedding length at chunk #" + i);
                }
                float[] embedding = new float[embeddingLength];
                for (int j = 0; j < embeddingLength; j++) {
                    embedding[j] = in.readFloat();
                }

                chunks.add(new IndexedDocumentChunk(sourceName, pageNumber, chunkIndex, text, embedding));
            }

            return List.copyOf(chunks);
        }
    }

    public boolean exists(Path indexPath) {
        return indexPath != null && Files.isRegularFile(indexPath.normalize());
    }

    private static byte[] readExactBytes(DataInputStream in, int length, int chunkIndex) throws IOException {
        byte[] buffer = in.readNBytes(length);
        if (buffer.length != length) {
            throw new EOFException("Unexpected end of stream while reading chunk #" + chunkIndex);
        }
        return buffer;
    }
}