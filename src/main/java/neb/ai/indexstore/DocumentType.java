package neb.ai.indexstore;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;

public enum DocumentType {

    PDF(".pdf"),
    DOCX(".docx"),
    MD(".md");

    private final String extension;

    DocumentType(String extension) {
        Objects.requireNonNull(extension, "extension cannot be null");
        String lower = extension.trim().toLowerCase(Locale.ROOT);
        this.extension = lower.startsWith(".") ? lower : "." + lower;
    }

    public String extension() {
        return extension;
    }

    public static Optional<DocumentType> fromExtension(String extension) {
        if (extension == null || extension.isBlank()) {
            return Optional.empty();
        }
        String lower = extension.trim().toLowerCase(Locale.ROOT);
        final String target = lower.startsWith(".") ? lower : "." + lower;

        return Arrays.stream(values())
                .filter(type -> type.extension.equals(target))
                .findFirst();
    }

    public static Optional<DocumentType> fromPath(Path filePath) {
        if (filePath == null || filePath.getFileName() == null) {
            return Optional.empty();
        }
        String fileName = filePath.getFileName().toString().toLowerCase(Locale.ROOT);
        return Arrays.stream(values())
                .filter(type -> fileName.endsWith(type.extension))
                .findFirst();
    }
}