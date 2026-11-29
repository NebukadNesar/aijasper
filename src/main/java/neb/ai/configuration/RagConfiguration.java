package neb.ai.configuration;

import neb.ai.embedding.TokenizerService;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

@Configuration
public class RagConfiguration {

    @Bean
    public TokenizerService tokenizerService(RagProperties properties) throws IOException {
        Path vocabPath = properties.embedding().vocabPath();
        Path resolvedVocab = vocabPath.toAbsolutePath().normalize();
        if (!Files.isRegularFile(resolvedVocab)) {
            throw new IllegalStateException("Vocabulary file not found: " + resolvedVocab);
        }
        return new TokenizerService(resolvedVocab, properties.embedding().maxSeqLength());
    }
}