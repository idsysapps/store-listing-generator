package com.trends.resolver;

import com.trends.domain.GuidingTrend;
import com.trends.dto.GuidingTrendConnection;
import com.trends.dto.GuidingTrendSummary;
import com.trends.dto.PageInfo;
import com.trends.repository.GuidingTrendRepository;
import io.quarkus.security.identity.SecurityIdentity;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Inject;
import org.eclipse.microprofile.graphql.DefaultValue;
import org.eclipse.microprofile.graphql.GraphQLApi;
import org.eclipse.microprofile.graphql.GraphQLException;
import org.eclipse.microprofile.graphql.Query;

import java.time.Duration;
import java.time.OffsetDateTime;
import java.time.ZoneOffset;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

@GraphQLApi
@ApplicationScoped
public class GuidingTrendResolver {

    private static final int MAX_LIMIT = 100;
    // These mirror store_listing/orchestration/guiding_trends.py.
    private static final double DECAY_PER_DAY = 0.8;
    private static final int RETIRE_FLOOR = 500;
    private static final int QUIET_DAYS = 14;

    @Inject
    GuidingTrendRepository repository;

    @Inject
    SecurityIdentity securityIdentity;

    @Query("guidingTrends")
    public GuidingTrendConnection getGuidingTrends(
            String search,
            @DefaultValue("false") boolean includeRetired,
            @DefaultValue("20") int limit,
            @DefaultValue("0") int offset) throws GraphQLException {
        if (securityIdentity == null || securityIdentity.isAnonymous()) {
            throw new GraphQLException("Authentication required");
        }

        int pageSize = Math.max(0, Math.min(limit, MAX_LIMIT));
        int start = Math.max(0, offset);
        String needle = search == null ? "" : search.trim().toLowerCase(Locale.ROOT);
        OffsetDateTime now = OffsetDateTime.now(ZoneOffset.UTC);

        List<GuidingTrendSummary> ranked = repository.findCandidates(includeRetired).stream()
                .map(trend -> toSummary(trend, now))
                .filter(trend -> includeRetired || !trend.getRetired())
                .filter(trend -> matches(trend, needle))
                .sorted(Comparator.comparing(GuidingTrendSummary::getRankScore).reversed()
                        .thenComparing(GuidingTrendSummary::getQuery))
                .toList();

        int total = ranked.size();
        int from = Math.min(start, total);
        int to = Math.min(from + pageSize, total);
        return new GuidingTrendConnection(
                ranked.subList(from, to), new PageInfo(to < total, start > 0, total));
    }

    private static boolean matches(GuidingTrendSummary trend, String needle) {
        return needle.isEmpty()
                || trend.getQuery().toLowerCase(Locale.ROOT).contains(needle)
                || trend.getAliases().stream()
                        .anyMatch(alias -> alias.toLowerCase(Locale.ROOT).contains(needle));
    }

    private static GuidingTrendSummary toSummary(GuidingTrend trend, OffsetDateTime now) {
        double days = Math.max(0, Duration.between(trend.lastSeenAt, now).toMillis() / 86_400_000.0);
        int heat = Math.max(0, (int) (trend.rankScore * Math.pow(DECAY_PER_DAY, days)));
        boolean retired = trend.retiredAt != null || days >= QUIET_DAYS || heat < RETIRE_FLOOR;
        return new GuidingTrendSummary(
                trend.id,
                trend.query,
                trend.aliases == null ? List.of() : List.of(trend.aliases),
                heat,
                trend.rankScore,
                trend.firstSeenAt,
                trend.lastSeenAt,
                trend.retiredAt,
                retired);
    }
}
