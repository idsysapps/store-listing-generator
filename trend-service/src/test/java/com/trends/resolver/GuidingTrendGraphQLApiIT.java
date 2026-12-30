package com.trends.resolver;

import com.trends.config.PostgresTestResource;
import com.trends.domain.GuidingTrend;
import io.quarkus.narayana.jta.QuarkusTransaction;
import io.quarkus.test.common.WithTestResource;
import io.quarkus.test.junit.QuarkusTest;
import io.quarkus.test.security.TestSecurity;
import io.restassured.http.ContentType;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;

import static io.restassured.RestAssured.given;
import static org.hamcrest.Matchers.contains;
import static org.hamcrest.Matchers.is;
import static org.hamcrest.Matchers.notNullValue;
import static org.hamcrest.Matchers.nullValue;

@QuarkusTest
@WithTestResource(PostgresTestResource.class)
class GuidingTrendGraphQLApiIT {

    private static void store(String query, int score, boolean retired) {
        GuidingTrend trend = new GuidingTrend();
        trend.query = query;
        trend.aliases = new String[] {query + " shirt"};
        trend.rankScore = score;
        trend.lastSeenAt = OffsetDateTime.now(ZoneOffset.UTC);
        trend.firstSeenAt = trend.lastSeenAt.minusDays(2);
        trend.retiredAt = retired ? trend.lastSeenAt : null;
        trend.persist();
    }

    @BeforeEach
    void seed() {
        QuarkusTransaction.requiringNew().run(() -> {
            store("pickleball mom", 6000, false);
            store("dog dad", 4000, false);
            store("old meme", 7000, true);
        });
    }

    @AfterEach
    void clear() {
        QuarkusTransaction.requiringNew().run(() -> GuidingTrend.deleteAll());
    }

    @Test
    @TestSecurity(user = "admin", roles = "admin")
    void shouldPageLiveGuidingTrends() {
        given()
                .contentType(ContentType.JSON)
                .body("""
                        {"query":"query { guidingTrends(limit: 1) { items { id query aliases rankScore lastHitScore firstSeenAt lastSeenAt retiredAt retired } pageInfo { totalCount hasNextPage hasPreviousPage } } }"}
                        """)
                .when()
                .post("/graphql")
                .then()
                .statusCode(200)
                .body("errors", nullValue())
                .body("data.guidingTrends.items.query", contains("pickleball mom"))
                .body("data.guidingTrends.items[0].aliases", contains("pickleball mom shirt"))
                .body("data.guidingTrends.items[0].lastHitScore", is(6000))
                .body("data.guidingTrends.items[0].retired", is(false))
                .body("data.guidingTrends.pageInfo.totalCount", is(2))
                .body("data.guidingTrends.pageInfo.hasNextPage", is(true));
    }

    @Test
    @TestSecurity(user = "admin", roles = "admin")
    void shouldIncludeRetiredTrendsOnRequest() {
        given()
                .contentType(ContentType.JSON)
                .body("""
                        {"query":"query { guidingTrends(search: \\"old\\", includeRetired: true) { items { query retired retiredAt } } }"}
                        """)
                .when()
                .post("/graphql")
                .then()
                .statusCode(200)
                .body("errors", nullValue())
                .body("data.guidingTrends.items[0].query", is("old meme"))
                .body("data.guidingTrends.items[0].retired", is(true))
                .body("data.guidingTrends.items[0].retiredAt", notNullValue());
    }
}
