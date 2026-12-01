package com.trends.event;

import io.quarkus.redis.datasource.ReactiveRedisDataSource;
import io.smallrye.mutiny.Uni;
import io.vertx.core.json.JsonObject;
import io.vertx.mutiny.redis.client.Response;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Inject;
import org.jboss.logging.Logger;

import java.time.Duration;
import java.time.Instant;
import java.util.Base64;
import java.util.UUID;

@ApplicationScoped
public class CeleryTaskDispatcher {

    private static final Logger LOG = Logger.getLogger(CeleryTaskDispatcher.class);
    private static final String CELERY_QUEUE = "celery";
    private static final Duration LISTING_REWRITE_TIMEOUT = Duration.ofSeconds(60);
    private static final Duration LISTING_REWRITE_POLL = Duration.ofMillis(250);

    @Inject
    ReactiveRedisDataSource redis;

    public Uni<String> dispatchTask(String taskName) {
        String taskId = UUID.randomUUID().toString();
        String correlationId = UUID.randomUUID().toString();

        String bodyJson = "[[], {}, {\"callbacks\": null, \"errbacks\": null, \"chain\": null, \"chord\": null}]";
        String bodyEncoded = Base64.getEncoder().encodeToString(bodyJson.getBytes());

        String message = """
            {
              "body": "%s",
              "content-encoding": "utf-8",
              "content-type": "application/json",
              "headers": {
                "lang": "py",
                "task": "%s",
                "id": "%s",
                "shadow": null,
                "eta": null,
                "expires": null,
                "group": null,
                "group_index": null,
                "retries": 0,
                "timelimit": [null, null],
                "root_id": "%s",
                "parent_id": null,
                "argsrepr": "()",
                "kwargsrepr": "{}",
                "origin": "trend-service"
              },
              "properties": {
                "correlation_id": "%s",
                "reply_to": "",
                "delivery_mode": 2,
                "delivery_info": {
                  "exchange": "",
                  "routing_key": "celery"
                },
                "priority": 0,
                "body_encoding": "base64",
                "delivery_tag": "%s"
              }
            }
            """.formatted(bodyEncoded, taskName, taskId, taskId, correlationId, taskId);

        LOG.infof("Dispatching Celery task %s (taskId=%s)", taskName, taskId);

        return redis.execute("LPUSH", CELERY_QUEUE, message)
                .replaceWith(taskId)
                .onFailure().invoke(e -> LOG.errorf(e, "Failed to dispatch Celery task %s", taskName));
    }

    public Uni<String> dispatchCreateCustomBrief(
            String description, String productType, boolean personalUse, String imageModel) {
        return dispatchCreateCustomBrief(description, productType, personalUse, imageModel, null);
    }

    public Uni<String> dispatchCreateCustomBrief(
            String description,
            String productType,
            boolean personalUse,
            String imageModel,
            String stylePreset) {
        String taskName = "store_listing.orchestration.tasks.create_custom_brief_task";
        String taskId = UUID.randomUUID().toString();
        String correlationId = UUID.randomUUID().toString();

        String descEscaped = description.replace("\\", "\\\\").replace("\"", "\\\"");
        String ptEscaped = productType.replace("\\", "\\\\").replace("\"", "\\\"");
        String personalUseStr = personalUse ? "true" : "false";
        String model = (imageModel == null || imageModel.isBlank()) ? "qwen_image_2.1" : imageModel.trim();
        String modelEscaped = model.replace("\\", "\\\\").replace("\"", "\\\"");
        String styleJson = "null";
        String styleRepr = "None";
        if (stylePreset != null && !stylePreset.isBlank()) {
            String styleEscaped = stylePreset.trim().replace("\\", "\\\\").replace("\"", "\\\"");
            styleJson = "\"" + styleEscaped + "\"";
            styleRepr = "'" + styleEscaped + "'";
        }
        String bodyJson = "[[\"" + descEscaped + "\", \"" + ptEscaped + "\", " + personalUseStr
                + ", \"" + modelEscaped + "\", " + styleJson
                + "], {}, {\"callbacks\": null, \"errbacks\": null, \"chain\": null, \"chord\": null}]";
        String bodyEncoded = Base64.getEncoder().encodeToString(bodyJson.getBytes());

        String message = """
            {
              "body": "%s",
              "content-encoding": "utf-8",
              "content-type": "application/json",
              "headers": {
                "lang": "py",
                "task": "%s",
                "id": "%s",
                "shadow": null,
                "eta": null,
                "expires": null,
                "group": null,
                "group_index": null,
                "retries": 0,
                "timelimit": [null, null],
                "root_id": "%s",
                "parent_id": null,
                "argsrepr": "('%s', '%s', %s, '%s', %s)",
                "kwargsrepr": "{}",
                "origin": "trend-service"
              },
              "properties": {
                "correlation_id": "%s",
                "reply_to": "",
                "delivery_mode": 2,
                "delivery_info": {
                  "exchange": "",
                  "routing_key": "celery"
                },
                "priority": 0,
                "body_encoding": "base64",
                "delivery_tag": "%s"
              }
            }
            """.formatted(
                bodyEncoded, taskName, taskId, taskId, descEscaped, ptEscaped, personalUseStr,
                modelEscaped, styleRepr, correlationId, taskId);

        LOG.infof(
                "Dispatching Celery task %s (taskId=%s, personalUse=%s, imageModel=%s, stylePreset=%s)",
                taskName, taskId, personalUse, model, stylePreset);

        return redis.execute("LPUSH", CELERY_QUEUE, message)
                .replaceWith(taskId)
                .onFailure().invoke(e -> LOG.errorf(e, "Failed to dispatch custom brief task"));
    }

    public Uni<Void> dispatchGenerateSingleBriefImage(int briefId) {
        String taskName = "store_listing.orchestration.tasks.generate_single_brief_image_task";
        String taskId = UUID.randomUUID().toString();
        String correlationId = UUID.randomUUID().toString();

        String bodyJson = "[[" + briefId + "], {}, {\"callbacks\": null, \"errbacks\": null, \"chain\": null, \"chord\": null}]";
        String bodyEncoded = Base64.getEncoder().encodeToString(bodyJson.getBytes());

        String message = """
            {
              "body": "%s",
              "content-encoding": "utf-8",
              "content-type": "application/json",
              "headers": {
                "lang": "py",
                "task": "%s",
                "id": "%s",
                "shadow": null,
                "eta": null,
                "expires": null,
                "group": null,
                "group_index": null,
                "retries": 0,
                "timelimit": [null, null],
                "root_id": "%s",
                "parent_id": null,
                "argsrepr": "(%d,)",
                "kwargsrepr": "{}",
                "origin": "trend-service"
              },
              "properties": {
                "correlation_id": "%s",
                "reply_to": "",
                "delivery_mode": 2,
                "delivery_info": {
                  "exchange": "",
                  "routing_key": "celery"
                },
                "priority": 0,
                "body_encoding": "base64",
                "delivery_tag": "%s"
              }
            }
            """.formatted(bodyEncoded, taskName, taskId, taskId, briefId, correlationId, taskId);

        LOG.infof("Dispatching Celery task %s for briefId=%d (taskId=%s)", taskName, briefId, taskId);

        return redis.execute("LPUSH", CELERY_QUEUE, message)
                .replaceWithVoid()
                .onFailure().invoke(e -> LOG.errorf(e, "Failed to dispatch Celery task for briefId=%d", briefId));
    }

    public Uni<String> dispatchRegenerateListingDescription(int briefId, String guidance) {
        String taskName = "store_listing.orchestration.tasks.regenerate_listing_description_task";
        String taskId = UUID.randomUUID().toString();
        String correlationId = UUID.randomUUID().toString();

        String guidanceText = guidance == null ? "" : guidance;
        String guidanceEscaped = jsonString(guidanceText);
        String bodyJson = "[[" + briefId + ", \"" + guidanceEscaped
                + "\"], {}, {\"callbacks\": null, \"errbacks\": null, \"chain\": null, \"chord\": null}]";
        String bodyEncoded = Base64.getEncoder().encodeToString(bodyJson.getBytes());

        String message = """
            {
              "body": "%s",
              "content-encoding": "utf-8",
              "content-type": "application/json",
              "headers": {
                "lang": "py",
                "task": "%s",
                "id": "%s",
                "shadow": null,
                "eta": null,
                "expires": null,
                "group": null,
                "group_index": null,
                "retries": 0,
                "timelimit": [null, null],
                "root_id": "%s",
                "parent_id": null,
                "argsrepr": "(%d, '%s')",
                "kwargsrepr": "{}",
                "origin": "trend-service"
              },
              "properties": {
                "correlation_id": "%s",
                "reply_to": "",
                "delivery_mode": 2,
                "delivery_info": {
                  "exchange": "",
                  "routing_key": "celery"
                },
                "priority": 0,
                "body_encoding": "base64",
                "delivery_tag": "%s"
              }
            }
            """.formatted(
                bodyEncoded, taskName, taskId, taskId, briefId, guidanceEscaped, correlationId, taskId);

        LOG.infof("Dispatching Celery task %s for briefId=%d (taskId=%s)", taskName, briefId, taskId);

        return redis.execute("LPUSH", CELERY_QUEUE, message)
                .replaceWith(taskId)
                .onFailure().invoke(
                        e -> LOG.errorf(e, "Failed to dispatch listing rewrite for briefId=%d", briefId));
    }

    /**
     * Waits for the Celery JSON result and returns the rewritten listing description.
     * Cost-book's regenerate button expects the new text in the GraphQL response.
     */
    public Uni<String> awaitListingRewrite(String taskId) {
        return awaitListingRewrite(taskId, LISTING_REWRITE_TIMEOUT, LISTING_REWRITE_POLL);
    }

    Uni<String> awaitListingRewrite(String taskId, Duration timeout, Duration pollInterval) {
        Instant deadline = Instant.now().plus(timeout);
        return pollListingRewrite(taskId, deadline, pollInterval);
    }

    private Uni<String> pollListingRewrite(String taskId, Instant deadline, Duration pollInterval) {
        String key = "celery-task-meta-" + taskId;
        return redis.execute("GET", key)
                .onItem().transformToUni(response -> {
                    JsonObject meta = parseCeleryMeta(response);
                    if (meta != null) {
                        String status = meta.getString("status");
                        if ("SUCCESS".equals(status)) {
                            return Uni.createFrom().item(listingFromResult(meta));
                        }
                        if ("FAILURE".equals(status)) {
                            return Uni.createFrom().failure(
                                    new IllegalStateException("Listing rewrite failed"));
                        }
                    }
                    if (Instant.now().isAfter(deadline)) {
                        return Uni.createFrom().failure(
                                new IllegalStateException("Listing rewrite timed out"));
                    }
                    return Uni.createFrom().voidItem()
                            .onItem().delayIt().by(pollInterval)
                            .onItem().transformToUni(ignored ->
                                    pollListingRewrite(taskId, deadline, pollInterval));
                });
    }

    private static JsonObject parseCeleryMeta(Response response) {
        if (response == null) {
            return null;
        }
        String raw = response.toString();
        if (raw == null || raw.isBlank() || "null".equalsIgnoreCase(raw)) {
            return null;
        }
        try {
            return new JsonObject(raw);
        } catch (Exception ignored) {
            return null;
        }
    }

    private static String listingFromResult(JsonObject meta) {
        Object resultValue = meta.getValue("result");
        if (!(resultValue instanceof JsonObject result)) {
            return null;
        }
        String taskStatus = result.getString("status");
        if ("rejected".equals(taskStatus) || "error".equals(taskStatus) || "not_found".equals(taskStatus)) {
            String reason = result.getString("reason", taskStatus);
            throw new IllegalStateException(reason);
        }
        return result.getString("listing_description");
    }

    private static String jsonString(String value) {
        return value
                .replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\r", "\\r")
                .replace("\n", "\\n")
                .replace("\t", "\\t");
    }
}
