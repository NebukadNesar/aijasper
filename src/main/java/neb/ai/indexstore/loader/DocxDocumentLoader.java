package neb.ai.indexstore.loader;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.DocumentType;
import neb.ai.indexstore.chunks.RawChunk;
import org.apache.poi.xwpf.usermodel.XWPFDocument;
import org.apache.poi.xwpf.usermodel.XWPFHeader;
import org.apache.poi.xwpf.usermodel.XWPFParagraph;
import org.apache.poi.xwpf.usermodel.XWPFTable;
import org.apache.poi.xwpf.usermodel.XWPFTableCell;
import org.apache.poi.xwpf.usermodel.XWPFTableRow;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/**
 * Spring {@code @Component} registered into the loader pipeline for {@link DocumentType#DOCX}.
 */
@Component
public class DocxDocumentLoader extends AbstractDocumentLoader {

    public DocxDocumentLoader(RagProperties properties) {
        super(properties);
    }

    @Override
    public List<RawChunk> loadFile(Path filePath) throws IOException {
        Objects.requireNonNull(filePath, "filePath cannot be null");
        String sourceName = filePath.getFileName().toString();
        StringBuilder sb = new StringBuilder();

        try (InputStream in = Files.newInputStream(filePath);
             XWPFDocument document = new XWPFDocument(in)) {

            for (XWPFHeader header : document.getHeaderList()) {
                appendParagraphs(sb, header.getParagraphs());
                appendTables(sb, header.getTables());
            }

            appendParagraphs(sb, document.getParagraphs());
            appendTables(sb, document.getTables());
        }

        return chunkText(sourceName, 1, sb.toString());
    }

    @Override
    public DocumentType documentType() {
        return DocumentType.DOCX;
    }

    private static void appendParagraphs(StringBuilder sb, List<XWPFParagraph> paragraphs) {
        for (XWPFParagraph paragraph : paragraphs) {
            appendText(sb, paragraph.getText());
        }
    }

    private static void appendTables(StringBuilder sb, List<XWPFTable> tables) {
        for (XWPFTable table : tables) {
            for (XWPFTableRow row : table.getRows()) {
                for (XWPFTableCell cell : row.getTableCells()) {
                    appendParagraphs(sb, cell.getParagraphs());
                }
            }
        }
    }

    private static void appendText(StringBuilder sb, String text) {
        if (text != null && !text.isBlank()) {
            sb.append(text.trim()).append(' ');
        }
    }
}