package neb.ai;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

@SpringBootApplication
@ConfigurationPropertiesScan("neb.ai")
public class AiJasperApplication {

    static void main(String[] args) {
        SpringApplication.run(AiJasperApplication.class, args);
    }
}