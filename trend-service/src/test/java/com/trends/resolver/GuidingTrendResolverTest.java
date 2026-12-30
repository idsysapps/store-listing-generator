package com.trends.resolver;

import com.trends.domain.GuidingTrend;
import com.trends.dto.GuidingTrendConnection;
import com.trends.dto.GuidingTrendSummary;
import com.trends.repository.GuidingTrendRepository;
import io.quarkus.security.identity.SecurityIdentity;
import org.eclipse.microprofile.graphql.GraphQLException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.mockito.InjectMocks;
import org.mockito.Mock;
import org.mockito.MockitoAnnotations;

import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.Mockito.*;

class GuidingTrendResolverTest {

    @Mock
    GuidingTrendRepository repository;

    @Mock
    SecurityIdentity securityIdentity;

    @InjectMocks
    GuidingTrendResolver resolver;

    private final OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);

    @BeforeEach
    void setUp() {
        MockitoAnnotations.openMocks(this);
        when(securityIdentity.isAnonymous()).thenReturn(false);
    }

    private GuidingTrend trend(int id, String query, int score, int daysAgo) {
        GuidingTrend trend = new GuidingTrend();
        trend.id = id;
        trend.query = query;
        trend.aliases = new String[] {query};
        trend.rankScore = score;
        trend.firstSeenAt = now.minusDays(daysAgo + 1);
        trend.lastSeenAt = now.minusDays(daysAgo);
        return trend;
    }

    private static List<String> queries(GuidingTrendConnection page) {
        return page.getItems().stream().map(GuidingTrendSummary::getQuery).toList();
    }

    @Test
    void ordersByCurrentHeatAfterDecay() throws GraphQLException {
        when(repository.findCandidates(false)).thenReturn(List.of(
                trend(1, "older meme", 8000, 5),
                trend(2, "pickleball mom", 5000, 0)));

        GuidingTrendConnection page = resolver.getGuidingTrends(null, false, 20, 0);

        assertEquals(List.of("pickleball mom", "older meme"), queries(page));
        GuidingTrendSummary older = page.getItems().get(1);
        assertEquals(8000, older.getLastHitScore());
        assertEquals(2621, older.getRankScore(), 2);
        assertFalse(older.getRetired());
    }

    @Test
    void pagesThroughTheList() throws GraphQLException {
        when(repository.findCandidates(false)).thenReturn(List.of(
                trend(1, "one trend", 7000, 0),
                trend(2, "two trend", 6000, 0),
                trend(3, "three trend", 5000, 0)));

        GuidingTrendConnection first = resolver.getGuidingTrends(null, false, 2, 0);
        GuidingTrendConnection second = resolver.getGuidingTrends(null, false, 2, 2);
        GuidingTrendConnection beyond = resolver.getGuidingTrends(null, false, 2, 10);

        assertEquals(List.of("one trend", "two trend"), queries(first));
        assertTrue(first.getPageInfo().getHasNextPage());
        assertFalse(first.getPageInfo().getHasPreviousPage());
        assertEquals(3, first.getPageInfo().getTotalCount());
        assertEquals(List.of("three trend"), queries(second));
        assertFalse(second.getPageInfo().getHasNextPage());
        assertTrue(second.getPageInfo().getHasPreviousPage());
        assertTrue(beyond.getItems().isEmpty());
    }

    @Test
    void leavesOutCooledTrendsUnlessAsked() throws GraphQLException {
        GuidingTrend live = trend(1, "live trend", 5000, 0);
        GuidingTrend cooled = trend(2, "cooled trend", 600, 5);
        GuidingTrend retired = trend(3, "retired trend", 5000, 20);
        retired.retiredAt = now.minusDays(6);
        when(repository.findCandidates(false)).thenReturn(List.of(live, cooled));
        when(repository.findCandidates(true)).thenReturn(List.of(live, cooled, retired));

        assertEquals(List.of("live trend"), queries(resolver.getGuidingTrends(null, false, 20, 0)));

        GuidingTrendConnection all = resolver.getGuidingTrends(null, true, 20, 0);
        assertEquals(3, all.getPageInfo().getTotalCount());
        assertTrue(all.getItems().get(1).getRetired());
        assertTrue(all.getItems().get(2).getRetired());
    }

    @Test
    void searchesQueriesAndAliases() throws GraphQLException {
        GuidingTrend meme = trend(1, "six seven", 5000, 0);
        meme.aliases = new String[] {"6-7 shirt"};
        when(repository.findCandidates(false)).thenReturn(List.of(meme, trend(2, "dog dad", 4000, 0)));

        assertEquals(List.of("six seven"), queries(resolver.getGuidingTrends("SEVEN", false, 20, 0)));
        assertEquals(List.of("six seven"), queries(resolver.getGuidingTrends("6-7", false, 20, 0)));
    }

    @Test
    void clampsPagingArguments() throws GraphQLException {
        when(repository.findCandidates(false)).thenReturn(List.of(trend(1, "dog dad", 4000, 0)));

        assertEquals(1, resolver.getGuidingTrends(null, false, 5000, -3).getItems().size());
        GuidingTrendConnection empty = resolver.getGuidingTrends(null, false, -1, 0);
        assertTrue(empty.getItems().isEmpty());
        assertEquals(1, empty.getPageInfo().getTotalCount());
    }

    @Test
    void requiresAuthentication() {
        when(securityIdentity.isAnonymous()).thenReturn(true);

        GraphQLException ex = assertThrows(GraphQLException.class,
                () -> resolver.getGuidingTrends(null, false, 20, 0));
        assertEquals("Authentication required", ex.getMessage());
    }
}
