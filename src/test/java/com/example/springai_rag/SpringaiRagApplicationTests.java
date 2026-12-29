package com.example.springai_rag;

import org.junit.jupiter.api.Test;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.bean.override.mockito.MockitoBean;

/** Start the real application graph without database connections or paid model requests. */
@SpringBootTest(properties = {
        "api-key=test-key-not-a-real-credential",
        "spring.ai.vectorstore.mariadb.initialize-schema=false"
})
class SpringaiRagApplicationTests {

    @MockitoBean
    private VectorStore vectorStore;

    @MockitoBean
    private JdbcTemplate jdbcTemplate;

    /** Verifies that Spring can construct the full bean graph with mocked database boundaries. */
	@Test
	void contextLoads() {
	}

}
