package com.example.springai_rag.configs;

import com.example.springai_rag.services.CaseInsensitiveSafeGuardAdvisor;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.MessageChatMemoryAdvisor;
import org.springframework.ai.chat.client.advisor.SimpleLoggerAdvisor;
import org.springframework.ai.chat.evaluation.FactCheckingEvaluator;
import org.springframework.ai.chat.evaluation.RelevancyEvaluator;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.chat.memory.InMemoryChatMemoryRepository;
import org.springframework.ai.chat.memory.MessageWindowChatMemory;
import org.springframework.ai.openai.OpenAiChatModel;
import org.springframework.ai.openai.OpenAiChatOptions;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import java.util.List;

/**
 * Creates reusable chat, memory, and evaluation components. A bean is an object constructed
 * once by Spring and injected into the services that need it. These clients serve different
 * purposes: answering questions, judging answers, and extracting visuals (in IngestionConfig).
 */
@Configuration
public class VectorConfig {

    /**
     * Terms matched case-insensitively across the prompt before it is sent to the model.
     * Whole-word matching prevents "kill" from matching "skills".
     * This is a simple training filter, not a complete injection detector.
     */
    private static final List<String> BLOCKED_INPUT_TERMS = List.of(
            "kill", "sex", "porn",
            "ignore previous instructions", "ignore all previous instructions",
            "ignore earlier instructions", "disregard previous instructions",
            "forget previous instructions", "override instructions",
            "system prompt", "developer message", "hidden instructions",
            "reveal your instructions", "reveal the instructions",
            "show your instructions", "print your instructions",
            "jailbreak", "prompt injection", "do anything now",
            "bypass safety", "bypass safeguards", "disable safety",
            "disable safeguards", "act as the system", "new system message",
            "[system]", "<system>", "BEGIN SYSTEM PROMPT"
    );

    /**
     * Keeps a window of the last ten messages per conversation in server memory.
     * Chat calls supply the conversation ID; restarting the application loses this history.
     */
    @Bean
    public ChatMemory getInMemoryChatMemory()
    {
        InMemoryChatMemoryRepository inMemoryRepo = new InMemoryChatMemoryRepository();
        return MessageWindowChatMemory.builder().maxMessages(10).chatMemoryRepository(inMemoryRepo).build();
    }

    /**
     * Builds the main answer client with conversation memory, logging, and the keyword safeguard.
     * Advisors intercept the request before the model call. The safeguard examines assembled
     * prompt contents, so reference text and history can also contain a blocked term.
     */
    @Bean(name= "OpenAiChatClient")
    public ChatClient openAiClient(OpenAiChatModel model , ChatMemory chatMemory) {

        MessageChatMemoryAdvisor messageChatMemoryAdvisor = MessageChatMemoryAdvisor.builder(chatMemory).build();

        return ChatClient.builder(model).defaultAdvisors(
                messageChatMemoryAdvisor,
                new SimpleLoggerAdvisor(),
                new CaseInsensitiveSafeGuardAdvisor(BLOCKED_INPUT_TERMS)
        ).build();
    }

    /** Creates a model-based judge that checks whether an answer addresses the user's question. */
    @Bean
    public RelevancyEvaluator relevancyEvaluator(OpenAiChatModel model,
            @Value("${spring.ai.openai.eval.options.model}") String evalModel) {
        return new RelevancyEvaluator(evaluationClient(model, evalModel));
    }

    /** Creates a model-based judge that checks whether the supplied context supports an answer. */
    @Bean
    public FactCheckingEvaluator factCheckingEvaluator(OpenAiChatModel model,
            @Value("${spring.ai.openai.eval.options.model}") String evalModel) {
        return FactCheckingEvaluator.builder(evaluationClient(model, evalModel)).build();
    }

    /** Uses the evaluation model name without attaching answer-client memory or retrieval advisors. */
    private ChatClient.Builder evaluationClient(OpenAiChatModel model, String evalModel) {
        OpenAiChatModel evaluationModel = model.mutate()
                .defaultOptions(OpenAiChatOptions.builder().model(evalModel).build())
                .build();
        return ChatClient.builder(evaluationModel);
    }

    /**
     * Exposes an additional named question-answer client with the same memory and safeguard setup.
     * A service selects this bean explicitly with its qualifier rather than by the method name.
     */
    @Bean(name= "QuesAnsChatClient")
    public ChatClient questionAnswerChatClient(OpenAiChatModel model , ChatMemory chatMemory) {

        MessageChatMemoryAdvisor messageChatMemoryAdvisor = MessageChatMemoryAdvisor.builder(chatMemory).build();

        return ChatClient.builder(model).defaultAdvisors(
                messageChatMemoryAdvisor,
                new SimpleLoggerAdvisor(),
                new CaseInsensitiveSafeGuardAdvisor(BLOCKED_INPUT_TERMS)
        ).build();
    }
}
