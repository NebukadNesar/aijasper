package neb.ai.configuration;

import neb.ai.indexstore.service.DocumentIngestionService;
import org.springframework.boot.ApplicationRunner;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

@Configuration
public class IngestConfiguration {

    @Bean
    public ApplicationRunner ingestionRunner(DocumentIngestionService ingestionService) {
        return _ -> ingestionService.syncAll();
    }
}
