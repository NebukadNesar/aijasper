package neb.ai.indexstore.loader;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.DocumentType;
import neb.ai.indexstore.chunks.RawChunk;
import org.apache.pdfbox.Loader;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.text.PDFTextStripper;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Spring {@code @Component} registered into the loader pipeline for {@link DocumentType#PDF}.
 */
@Component
public class PdfDocumentLoader extends AbstractDocumentLoader {

    public PdfDocumentLoader(RagProperties properties) {
        super(properties);
    }

    @Override
    public List<RawChunk> loadFile(Path filePath) throws IOException {
        String sourceName = filePath.getFileName().toString();
        List<RawChunk> chunks = new ArrayList<>();

        try (PDDocument document = Loader.loadPDF(filePath.toFile())) {
            PDFTextStripper stripper = new PDFTextStripper();
            int totalPages = document.getNumberOfPages();

            for (int page = 1; page <= totalPages; page++) {
                stripper.setStartPage(page);
                stripper.setEndPage(page);
                String pageText = stripper.getText(document);
                chunks.addAll(chunkText(sourceName, page, pageText));
            }
        }
        return chunks;
    }

    @Override
    public DocumentType documentType() {
        return DocumentType.PDF;
    }
}