# Stage 1: Build/Prepare static assets
FROM alpine:3.20 AS builder
WORKDIR /src
COPY index.html style.css app.js ./

# Stage 2: Runtime Nginx unprivileged (non-root user UID 101)
FROM nginxinc/nginx-unprivileged:1.27-alpine AS runtime

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /src/ /usr/share/nginx/html/

EXPOSE 8080

CMD ["nginx", "-g", "daemon off;"]
