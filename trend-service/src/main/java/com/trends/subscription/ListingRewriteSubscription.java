package com.trends.subscription;

import com.trends.dto.ListingRewriteStatus;
import io.quarkus.redis.datasource.ReactiveRedisDataSource;
import io.quarkus.security.identity.SecurityIdentity;
import io.smallrye.graphql.api.Subscription;
import io.smallrye.mutiny.Multi;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Inject;
import org.eclipse.microprofile.graphql.GraphQLApi;
import org.eclipse.microprofile.graphql.GraphQLException;

@GraphQLApi
@ApplicationScoped
public class ListingRewriteSubscription {

    @Inject
    ReactiveRedisDataSource redis;

    @Inject
    SecurityIdentity securityIdentity;

    @Subscription
    public Multi<ListingRewriteStatus> listingRewrite(int briefId) throws GraphQLException {
        if (securityIdentity == null || securityIdentity.isAnonymous()) {
            throw new GraphQLException("Authentication required");
        }
        Multi<ListingRewriteStatus> live = redis.pubsub(String.class)
                .subscribe(ListingRewriteStatuses.CHANNEL)
                .map(ListingRewriteStatuses::parse)
                .select().where(status -> ListingRewriteStatuses.forBrief(status, briefId));
        return redis.value(String.class)
                .get(ListingRewriteStatuses.statusKey(briefId))
                .onFailure().recoverWithItem((String) null)
                .onItem().transformToMulti(json -> ListingRewriteStatuses.startingWith(
                        ListingRewriteStatuses.parse(json), briefId, live));
    }
}
