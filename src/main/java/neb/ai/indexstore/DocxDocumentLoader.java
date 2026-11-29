package neb.ai.indexstore;

import neb.ai.configuration.RagProperties;
import neb.ai.indexstore.loader.DocumentChunk;
import org.apache.poi.xwpf.usermodel.*;
import org.springframework.stereotype.Component;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

@Component
public class DocxDocumentLoader extends AbstractDocumentLoader {

    public DocxDocumentLoader(RagProperties properties) {
        super(properties);
    }

    @Override
    public boolean supports(Path path) {
        return hasExtension(path, ".docx");
    }

    @Override
    public List<DocumentChunk> loadFile(Path filePath) throws IOException {
        String sourceName = filePath.getFileName().toString();
        StringBuilder sb = new StringBuilder();

        try (InputStream in = Files.newInputStream(filePath);
             XWPFDocument document = new XWPFDocument(in)) {

            for (XWPFParagraph paragraph : document.getParagraphs()) {
                String text = paragraph.getText();
                if (text != null && !text.isBlank()) {
                    sb.append(text.trim()).append(' ');
                }
            }

            for (XWPFTable table : document.getTables()) {
                for (XWPFTableRow row : table.getRows()) {
                    for (XWPFTableCell cell : row.getTableCells()) {
                        String cellText = cell.getText();
                        if (cellText != null && !cellText.isBlank()) {
                            sb.append(cellText.trim()).append(' ');
                        }
                    }
                }
            }
        }

        return chunkText(sourceName, 1, sb.toString());
    }
}