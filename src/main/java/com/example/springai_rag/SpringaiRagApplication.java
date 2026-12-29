package com.example.springai_rag;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Starts the training application. Spring discovers components in this package and its
 * subpackages, builds their dependencies, and exposes the controllers as HTTP endpoints.
 */
@SpringBootApplication
public class SpringaiRagApplication {

    /** Hands command-line arguments to Spring Boot; no ingestion runs automatically here. */
	public static void main(String[] args) {
		SpringApplication.run(SpringaiRagApplication.class, args);
	}

}
