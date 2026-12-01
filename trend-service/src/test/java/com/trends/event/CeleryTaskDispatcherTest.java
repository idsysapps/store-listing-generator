package com.trends.event;

import io.quarkus.redis.datasource.ReactiveRedisDataSource;
import io.smallrye.mutiny.Uni;
import io.vertx.mutiny.redis.client.Response;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.MockitoAnnotations;

import java.time.Duration;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

class CeleryTaskDispatcherTest {

    @Mock
    ReactiveRedisDataSource redis;

    @InjectMocks
    CeleryTaskDispatcher celeryTaskDispatcher;

    @SuppressWarnings("unchecked")
    @BeforeEach
    void setUp() {
        MockitoAnnotations.openMocks(this);
        when(redis.execute(anyString(), anyString(), anyString()))
                .thenReturn(Uni.createFrom().item(Response.newInstance(null)));
        when(redis.execute(eq("GET"), anyString()))
                .thenReturn(Uni.createFrom().nullItem());
    }

    @Test
    void testDispatchTask_PushesToCeleryQueue() {
        String taskName = "store_listing.orchestration.tasks.curate_seeds_task";

        Uni<String> result = celeryTaskDispatcher.dispatchTask(taskName);
        String taskId = result.await().indefinitely();

        assertNotNull(taskId);
        assertFalse(taskId.isEmpty());

        ArgumentCaptor<String> messageCaptor = ArgumentCaptor.forClass(String.class);
        verify(redis).execute(eq("LPUSH"), eq("celery"), messageCaptor.capture());

        String message = messageCaptor.getValue();
        assertTrue(message.contains("\"task\": \"" + taskName + "\""));
        assertTrue(message.contains("\"origin\": \"trend-service\""));
    }

    @Test
    void testDispatchTask_BodyContainsEmptyArgs() {
        String taskName = "store_listing.orchestration.tasks.generate_design_briefs_task";

        celeryTaskDispatcher.dispatchTask(taskName).await().indefinitely();

        ArgumentCaptor<String> messageCaptor = ArgumentCaptor.forClass(String.class);
        verify(redis).execute(eq("LPUSH"), eq("celery"), messageCaptor.capture());

        String message = messageCaptor.getValue();
        assertTrue(message.contains("\"body\""));
        assertTrue(message.contains("\"body_encoding\": \"base64\""));
        assertTrue(message.contains("\"argsrepr\": \"()\""));
    }

    @Test
    void testDispatchTask_ReturnsUniqueTaskIds() {
        String taskName = "store_listing.orchestration.tasks.curate_seeds_task";

        String id1 = celeryTaskDispatcher.dispatchTask(taskName).await().indefinitely();
        String id2 = celeryTaskDispatcher.dispatchTask(taskName).await().indefinitely();

        assertNotEquals(id1, id2);
    }

    @Test
    void testDispatchCreateCustomBrief_DefaultsImageModelToQwen() {
        celeryTaskDispatcher
                .dispatchCreateCustomBrief("a personal shirt", "dtf_apparel", true, null)
                .await().indefinitely();

        ArgumentCaptor<String> messageCaptor = ArgumentCaptor.forClass(String.class);
        verify(redis).execute(eq("LPUSH"), eq("celery"), messageCaptor.capture());

        String message = messageCaptor.getValue();
        assertTrue(message.contains("create_custom_brief_task"));
        assertTrue(message.contains("qwen_image_2.1"));
        assertTrue(message.contains("true"));
    }

    @Test
    void testDispatchCreateCustomBrief_PassesFlux2Dev() {
        celeryTaskDispatcher
                .dispatchCreateCustomBrief("a personal shirt", "dtf_apparel", true, "flux2_dev")
                .await().indefinitely();

        ArgumentCaptor<String> messageCaptor = ArgumentCaptor.forClass(String.class);
        verify(redis).execute(eq("LPUSH"), eq("celery"), messageCaptor.capture());

        String message = messageCaptor.getValue();
        assertTrue(message.contains("flux2_dev"));
    }

    @Test
    void testDispatchCreateCustomBrief_PassesStylePreset() {
        celeryTaskDispatcher
                .dispatchCreateCustomBrief(
                        "a personal shirt", "dtf_apparel", true, "qwen_image_2.1", "photorealistic")
                .await().indefinitely();

        ArgumentCaptor<String> messageCaptor = ArgumentCaptor.forClass(String.class);
        verify(redis).execute(eq("LPUSH"), eq("celery"), messageCaptor.capture());

        String message = messageCaptor.getValue();
        assertTrue(message.contains("photorealistic"));
    }

    @Test
    void testDispatchRegenerateListingDescription_PushesGuidance() {
        celeryTaskDispatcher
                .dispatchRegenerateListingDescription(7, "Mention Sunday mornings.")
                .await().indefinitely();

        ArgumentCaptor<String> messageCaptor = ArgumentCaptor.forClass(String.class);
        verify(redis).execute(eq("LPUSH"), eq("celery"), messageCaptor.capture());

        String message = messageCaptor.getValue();
        assertTrue(message.contains("regenerate_listing_description_task"));
        assertTrue(message.contains("Mention Sunday mornings."));
    }

    @Test
    void testAwaitListingRewrite_ReturnsDescriptionFromCeleryResult() {
        Response response = mock(Response.class);
        when(response.toString()).thenReturn(
                "{\"status\":\"SUCCESS\",\"result\":{\"status\":\"success\","
                        + "\"brief_id\":7,\"listing_description\":\"For coffee lovers on Sunday.\"}}");
        when(redis.execute(eq("GET"), eq("celery-task-meta-task-1")))
                .thenReturn(Uni.createFrom().item(response));

        String listing = celeryTaskDispatcher
                .awaitListingRewrite("task-1", Duration.ofSeconds(1), Duration.ofMillis(10))
                .await().indefinitely();

        assertEquals("For coffee lovers on Sunday.", listing);
    }
}
